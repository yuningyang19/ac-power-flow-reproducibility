function check_operating_references(mp, exports, comparisons)
% Independently bracket the reported continuation event with MATPOWER PF.
addpath(mp); install_matpower(1,0,0);
opts = mpoption('verbose',0,'out.all',0,'pf.tol',1e-10, ...
    'pf.enforce_q_lims',0,'exp.use_legacy_core',1);
data = readtable(comparisons,'TextType','string','VariableNamingRule','preserve');
if ismember('method',data.Properties.VariableNames)
    data = data(data.method=="predictor_center",:);
else
    data = data(data.status=="eligible",:);
end
for i = 1:height(data)
    row = data(i,:);
    name = row.("case");
    s = load(fullfile(exports,name+".mat"));
    src = struct('version','2','baseMVA',s.baseMVA,'bus',s.bus, ...
        'gen',s.gen,'branch',s.branch);
    src.gen(:,6) = src.bus(src.gen(:,1),8);
    if row.reference_event=="fold"
        fprintf('%s %d fold: see the two continuation traces\n',name,row.direction);
        continue;
    end
    j = row.direction+1;
    epsilon = max(2e-8, .001*row.reference);
    step = [row.reference-epsilon,row.reference+epsilon];
    slack = zeros(2,3);
    for k = 1:2
        case_at = src;
        case_at.bus(:,3:4) = src.bus(:,3:4)+step(k)*[s.dp(:,j) s.dq(:,j)];
        [sol,ok] = runpf(case_at,opts);
        assert(ok);
        slack(k,:) = check_slacks(sol,src);
    end
    types = ["voltage","reactive","thermal"];
    event = find(types==row.reference_event);
    fprintf('%s %d %s: slack before %.6g, after %.6g, delta lambda %.6g\n', ...
        name,row.direction,row.reference_event,slack(1,event),slack(2,event),epsilon);
    assert(all(slack(1,:)>0) && slack(2,event)<0, ...
        'Expected a crossing. All before: %s. All after: %s.',mat2str(slack(1,:)),mat2str(slack(2,:)));
end
end

function slack = check_slacks(sol,src)
voltage = min([sol.bus(:,8)-src.bus(:,13); src.bus(:,12)-sol.bus(:,8)]);
on = src.gen(:,8)>0;
group = src.gen(on,1);
n = size(src.bus,1);
buses = unique(group);
[Y,~,~] = makeYbus(src.baseMVA,src.bus,src.branch);
v = sol.bus(:,8).*exp(1i*sol.bus(:,9)*pi/180);
q = imag(v.*conj(Y*v))*src.baseMVA+sol.bus(:,4);
lo = accumarray(group,src.gen(on,5),[n,1]);
hi = accumarray(group,src.gen(on,4),[n,1]);
reactive = min([q(buses)-lo(buses); hi(buses)-q(buses)])/src.baseMVA;
rated = src.branch(:,11)>0 & src.branch(:,6)>0;
flow = max(hypot(sol.branch(rated,14),sol.branch(rated,15)), ...
    hypot(sol.branch(rated,16),sol.branch(rated,17)));
thermal = min(src.branch(rated,6)-flow)/src.baseMVA;
slack = [voltage,reactive,thermal];
end
