"""Set 3: the archived generator with other settings. python gen3.py INPUTS OUT SEALED SEED
Six insider types (the four of sets 1 and 2, copying after hours, and a slow small leak), eight of each per cohort; ten slow-increase insiders and
eight of each kind of harmless change per cohort; daily variation 10% in cohorts 1-4 and 50% in cohorts 5-8 (sets 1 and 2 used 25%)."""
import sys; sys.path.insert(0,'/mnt/project-files/thesis/ro12_test')
import generate_cohorts as g
i,o,s,seed=sys.argv[1:5]; g.TYPES=g.TYPES+['N1_after_hours_copying','N2_slow_leak']; g.PER_TYPE=8; v,n=g.vary,[0]
def vary(x,level,sd): n[0]+=1; return v(x,1 if n[0]<=4 else 3,sd)
g.vary=vary; sys.argv=['gen','--inputs',i,'--out',o,'--sealed',s,'--seed',seed]; g.main()
