function export_operating_limits(mp, pglib, output, names)
% Export nominal loads and a feasible dispatch with the original limits.
addpath(mp); install_matpower(1,0,0);
if nargin < 4
    names = {'pglib_opf_case179_goc','pglib_opf_case500_goc','pglib_opf_case1354_pegase'};
end
opts = mpoption('verbose',0,'out.all',0,'pf.tol',1e-10, ...
    'pf.enforce_q_lims',0,'opf.violation',1e-8,'exp.use_legacy_core',1);
for k = 1:numel(names)
    name = names{k};
    [~,stem] = fileparts(name);
    source = loadcase(fullfile(pglib,[name '.m']));
    [point,ok] = runpf(source,opts);
    seed = 'PF';
    if ~ok || ~interior(point,source)
        dispatch = source;
        dispatch.bus(:,12) = source.bus(:,12)-.003;
        dispatch.bus(:,13) = source.bus(:,13)+.003;
        reserve = .02*(source.gen(:,4)-source.gen(:,5));
        dispatch.gen(:,4) = source.gen(:,4)-reserve;
        dispatch.gen(:,5) = source.gen(:,5)+reserve;
        dispatch.branch(:,6) = .98*source.branch(:,6);
        try
            [point,ok] = runopf(dispatch,opts);
        catch err
            % A reserve can invalidate the zero reactive bound of a dispatchable load.
            if contains(err.message,'makeAvl:')
                mark_excluded(output,stem,'invalid reactive bounds for a dispatchable load');
                continue;
            end
            rethrow(err);
        end
        seed = 'reserve_OPF_PF';
        if ok
            % Use the dispatch and voltage setpoints from OPF, then solve
            % the fixed-type equations to the tighter PF residual tolerance.
            [found,loc] = ismember(point.gen(:,1),point.bus(:,1));
            assert(all(found));
            point.gen(:,6) = point.bus(loc,8);
            [point,ok] = runpf(point,opts);
        end
    end
    if ~ok || ~interior(point,source)
        mark_excluded(output,stem,['no interior baseline using ' seed]);
        continue;
    end
    point.bus(:,12:13) = source.bus(:,12:13);
    point.gen(:,4:5) = source.gen(:,4:5);
    point.branch(:,6) = source.branch(:,6);
    point = ext2int(point);
    bus = point.bus;
    branch = point.branch;
    gen = point.gen;
    baseMVA = point.baseMVA;
    [ref,pv,pq] = bustypes(bus,gen);
    assert(numel(ref)==1 && numel(ref)+numel(pv)+numel(pq)==size(bus,1));
    bus(pq,2) = 1;
    bus(pv,2) = 2;
    bus(ref,2) = 3;
    load = bus(:,3:4).*(bus(:,3)>0);
    weights = ones(size(bus,1),3);
    [~,idx] = max(load(pq,1));
    center = bus(pq(idx),1);
    lines = branch(branch(:,11)>0,1:2);
    weights(:,2) = ismember(bus(:,1),lines(any(lines==center,2),:));
    rng(8003,'twister');
    weights(:,3) = .1+rand(size(bus,1),1);
    dp = load(:,1).*weights;
    dq = load(:,2).*weights;
    scale = sum(load(:,1))./sum(dp,1);
    dp = dp.*scale;
    dq = dq.*scale;
    save(fullfile(output,[stem '.mat']),'bus','branch','gen','baseMVA','dp','dq','seed','-v7');
    fprintf('%s exported using %s\n',name,seed);
end
end

function good = interior(point,source)
bus = point.bus(:,2)~=4;
gen = point.gen(:,8)>0;
branch = point.branch(:,11)>0 & source.branch(:,6)>0;
v = point.bus(bus,8);
q = point.gen(gen,3);
qmin = source.gen(gen,5);
qmax = source.gen(gen,4);
% For a fixed-Q unit accept the equality up to the solver tolerance.
qmargin = min(.0001,.01*(qmax-qmin));
flows = max(hypot(point.branch(branch,14),point.branch(branch,15)), ...
    hypot(point.branch(branch,16),point.branch(branch,17)));
good = all(v>source.bus(bus,13)+1e-5 & v<source.bus(bus,12)-1e-5) ...
    && all(q>=qmin+qmargin-1e-7 & q<=qmax-qmargin+1e-7) ...
    && all(flows<source.branch(branch,6)-1e-4);
end

function mark_excluded(folder,stem,reason)
path = fullfile(folder,[stem '.excluded']);
fid = fopen(path,'w');
assert(fid>=0);
fprintf(fid,'%s\n',reason);
fclose(fid);
fprintf('%s skipped: %s\n',stem,reason);
end
