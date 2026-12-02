function export_nominal_panel(mp, data, output, name, mode, points_only)
% Export fixed-type nominal points and three load rays from published cases.
% 'archive' uses the historical CPF option set and 22 sampled directions.
% 'matpower' checks the fold at two step sizes; 'polar' exports inputs only.
if nargin < 6, points_only = 0; end
addpath(mp); install_matpower(1,0,0);
opts = mpoption('verbose',0,'out.all',0,'pf.tol',1e-10, ...
    'cpf.stop_at','NOSE','cpf.adapt_step',1);
if ~strcmp(mode,'archive')
    opts = mpoption(opts,'exp.use_legacy_core',1);
end

from_pglib = startsWith(name,'pglib_');
if from_pglib
    source = loadcase(fullfile(data,[name '.m']));
else
    source = loadcase(name);
end
[point,ok] = runpf(source,opts);
if ~ok && from_pglib
    point = runopf(source,opts);
    ok = point.success;
end
assert(ok,'Nominal PF/OPF did not converge for %s',name);
source_buses = size(source.bus,1);

if strcmp(mode,'archive')
    direction_base = source;
    cpf_base = source;
    count = 22;
else
    point = ext2int(point);
    direction_base = point;
    cpf_base = int2ext(point);
    count = 3;
end
bus = point.bus;
branch = point.branch;
baseMVA = point.baseMVA;
online = ismember(bus(:,1),point.gen(point.gen(:,8)>0,1));
bus(bus(:,2)==2 & ~online,2) = 1;
if ~strcmp(mode,'archive')
    [ref,pv,pq] = bustypes(bus,point.gen);
    bus(pq,2) = 1;
    bus(pv,2) = 2;
    bus(ref,2) = 3;
end
assert(sum(bus(:,2)==3)==1 && all(ismember(bus(:,2),[1 2 3])));

dbus = direction_base.bus;
dbranch = direction_base.branch;
loads = dbus(:,3:4).*(dbus(:,3)>0);
pq = find(dbus(:,2)==1);
[~,i] = max(loads(pq,1));
center = dbus(pq(i),1);
lines = dbranch(dbranch(:,11)>0,1:2);
neighbors = lines(any(lines==center,2),:);
weights = ones(size(dbus,1),count);
weights(:,2) = ismember(dbus(:,1),neighbors(:));
for j = 3:count
    rng(8000+j,'twister');
    weights(:,j) = .1+rand(size(dbus,1),1);
end
dp = loads(:,1).*weights;
dq = loads(:,2).*weights;
scale = sum(loads(:,1))./sum(dp,1);
dp = dp.*scale;
dq = dq.*scale;
save(fullfile(output,[name '_dir0.mat']),'bus','branch','baseMVA','dp','dq','-v7');
if points_only || strcmp(mode,'polar'), return; end

if strcmp(mode,'archive')
    active = (1:size(dbus,1))';
else
    active = point.order.bus.status.on;
end
fid = fopen(fullfile(output,[name '.csv']),'w');
assert(fid>=0);
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'case,source_buses,buses,direction,cpf_coarse,cpf,state\n');
for j = 1:3
    target = cpf_base;
    target.bus(active,3:4) = cpf_base.bus(active,3:4)+[dp(:,j) dq(:,j)];
    if strcmp(mode,'archive')
        coarse = fold(cpf_base,target,opts);
        fine = fold(cpf_base,target,mpoption(opts,'cpf.step_max',.05));
    else
        coarse = fold(cpf_base,target,mpoption(opts,'cpf.step_max',.10));
        fine = fold(cpf_base,target,mpoption(opts,'cpf.step_max',.05));
    end
    state = 'nose';
    if ~all(isfinite([coarse fine]))
        state = 'cpf_unresolved';
    elseif abs(coarse-fine) > max(2e-9,2e-6*max(coarse,fine))
        state = 'cpf_disagrees';
    end
    % The archived panel used the first CPF value.
    if strcmp(mode,'archive'), selected = coarse; else, selected = fine; end
    fprintf(fid,'%s,%d,%d,%d,%.16g,%.16g,%s\n',name,source_buses,size(bus,1), ...
        j-1,coarse,selected,state);
    fprintf('%s direction %d, numerical fold %.9g (%s)\n',name,j-1,selected,state);
end
end

function value = fold(base,target,opts)
value = NaN;
try
    [result,ok] = runcpf(base,target,opts);
    if ok && contains(result.cpf.done_msg,'Reached steady state loading limit')
        value = result.cpf.max_lam;
    end
catch err
    fprintf('CPF failed: %s\n',err.message);
end
end
