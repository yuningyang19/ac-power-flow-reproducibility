function fold_from_anchors(mp,input,anchors,name,output)
% Continue each archived fixed-type ray from a corrected pre-fold point.
addpath(mp); install_matpower(1,0,0);
opts = mpoption('verbose',0,'out.all',0,'pf.tol',1e-10, ...
    'cpf.stop_at','NOSE','cpf.adapt_step',1);
source = loadcase(name);
data = load(input,'dp','dq');
count = size(source.bus,1);
temporary = [output '.tmp'];
fid = fopen(temporary,'w');
assert(fid>=0);
fprintf(fid,'case,source_buses,buses,direction,cpf_coarse,cpf,state\n');
for j = 1:3
    delta = [data.dp(:,j) data.dq(:,j)];
    info = load(fullfile(anchors,sprintf('%s_dir0_%d.mat',name,j-1)));
    base = source;
    base.bus(:,3:4) = base.bus(:,3:4)+info.anchor*delta;
    base.bus(:,8) = abs(info.volts(:));
    base.bus(:,9) = angle(info.volts(:))*180/pi;
    target = base;
    target.bus(:,3:4) = base.bus(:,3:4)+delta;
    coarse = info.anchor + tail(base,target,opts);
    state = 'nose';
    if ~isfinite(coarse)
        state = 'cpf_unresolved';
    end
    fprintf(fid,'%s,%d,%d,%d,%.16g,%.16g,%s\n',name,count,count,j-1,coarse,coarse,state);
    fprintf('%s direction %d, numerical fold %.9g (%s)\n',name,j-1,coarse,state);
end
fclose(fid);
movefile(temporary,output,'f');
end

function value = tail(base,target,opts)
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
