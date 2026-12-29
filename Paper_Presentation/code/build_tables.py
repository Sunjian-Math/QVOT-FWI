"""Generate paper-oriented tables from original frozen data and mechanism receipts."""
from pathlib import Path
import csv,json,argparse,hashlib,shutil
import numpy as np
M=('NL2','GSOT','VUOT','QVOT')
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def save(p,rs):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def main(r,o):
 layer=rows(r/'Case01_ThreeLayer/metrics.csv')
 cp=r/'Case02_Circle'
 circle=rows(cp/'metrics.csv')
 square=rows(r/'Case03_SquareNoise/metrics.csv')
 sg=rows(r/'Case03_SquareNoise/metrics_grouped.csv')
 marm=rows(r/'Case04_Marmousi/metrics.csv')
 wp=r/'Mechanism_Experiments/R350_Waveform_Mechanism_20261226/results'
 gp=r/'Mechanism_Experiments/FWI_Graph_Mechanism_Experiments_20261226/results'
 direction=rows(wp/'direction_summary.csv'); neigh=rows(wp/'neighbor_direction_summary.csv'); cert=rows(wp/'sharp_certificate_summary.csv')
 # Report all 3 scenarios and both first-order/neighbor checks, not just one favorable statistic.
 rr=[]
 for d in direction:
  n=next(x for x in neigh if x['scenario']==d['scenario'] and x['method']==d['method'])
  c=next(x for x in cert if x['scenario']==d['scenario'])
  rr.append(dict(scenario=d['scenario'],method=d['method'],sampled_nonzero=d['direction_total_nonzero'],correct_direction=d['correct_count'],wrong_direction=d['wrong_count'],neutral=d['neutral_count'],failed=d['failure_count'],left_contiguous_sampled_correct_limit_cycles=d['left_bound_x'],right_contiguous_sampled_correct_limit_cycles=d['right_bound_x'],neighbor_objective_decreasing=n['actual_decrease_count'],neighbor_objective_increasing=n['actual_increase_count'],neighbor_neutral=n['actual_neutral_count'],neighbor_failed=n['actual_failure_count'],gradient_neighbor_disagreements=n['gradient_actual_disagreement_count'],sharp_sufficient_certificate_count=c['sharp_certified'] if d['method']=='QVOT' else '',sharp_false_certificate_count=c['sharp_false_certificate_count'] if d['method']=='QVOT' else ''))
 save(o/'Table2_Waveform_Mechanisms.csv',rr)
 g=rows(gp/'graph_direction_sweep.csv'); ed=[]
 for m in M:
  a=next(x for x in g if x['prediction_archive']==m and float(x['weight_multiplier'])==1)
  for direction_name in ['source','receiver','time','cross_sign']:
   t=[x for x in g if x['prediction_archive']==m and x['edge_family']==direction_name and float(x['weight_multiplier'])==1e-6][0]
   ed.append(dict(archived_prediction_method=m,graph_family=direction_name,native_energy_share_pct=100*float(a['energy_'+direction_name])/(2*float(a['native_J'])),coarse_beta=float(t['coarse_beta']),relative_limit_error_at_lambda_1e_minus6=float(t['relative_asymptotic_error']),linear_residual=float(t['laplacian_relative_residual'])))
 assert all(abs(sum(q['native_energy_share_pct'] for q in ed if q['archived_prediction_method']==m)-100)<1e-5 for m in M)
 save(o/'Table3_Graph_Checks.csv',ed)
 layer_cols=['method','d1_m','d2_m','v2_m_s','v3_m_s','rmse_m_s','relative_model_L2_pct','ssim','accepted_total','evaluations_total','optimization_forwards_total','scan_forwards_total','recorded_solver_stages_s','inclusive_method_wall_s','full14_wave_relative']
 save(o/'Table4_ThreeLayer_Physical_and_Cost.csv',[{k:d[k] for k in layer_cols} for d in layer if d['method'] in M])
 circ_out=[]
 for d in circle:
  m=d['method'];hist=json.loads((cp/'results'/m/'history.json').read_text()); assert len(hist)==int(d['iterations'])
  last=hist[-1]
  assert abs(float(last['rmse_m_s'])-float(d['RMSE_m_s']))<1e-6
  circ_out.append(dict(method=m,accepted_steps=int(d['iterations']),global_RMSE_m_s=float(d['RMSE_m_s']),relative_L2_pct=float(d['RE_pct']),SSIM=float(d['SSIM']),center_velocity_m_s=float(d['center_m_s']),center_bias_m_s=float(d['center_m_s'])-2400,mean_anomaly_velocity_m_s=float(d['anomaly_mean_m_s']),source_frequency_Hz=float(last['frequency_hz']),source_delay_ms=float(last['delay_ms']),native_objective_evaluations=int(d['total_optimizer_evaluations']),recorded_total_compute_s=float(d['total_compute_seconds'])))
 save(o/'Table5_Circle_Structural_and_Source.csv',circ_out)
 save(o/'Table6a_Square_Individual_28.csv',[{k:d[k] for k in ('method','case','noise_pct','seed','first_accepted_step','rmse_m_s','relative_l2_pct','ssim','center_rmse_m_s','center_bias_m_s','center_contrast_recovery_pct','total_s')} for d in square])
 r6=[]
 for d in sg:
  if d['noise_pct']=='all':continue
  mm=[x for x in square if x['method']==d['method'] and float(x['noise_pct'])==float(d['noise_pct'])]
  mm=sorted(mm,key=lambda x:int(x['seed']))
  assert len(mm)==int(d['n'])
  for k in ('rmse_m_s','ssim','center_rmse_m_s','center_bias_m_s','total_s'):
   vals=np.array([float(a[k]) for a in mm]);assert abs(vals.mean()-float(d[k+'_mean']))<1e-8
   if len(mm)>1:assert abs(vals.std(ddof=1)-float(d[k+'_sample_sd']))<1e-8
  r6.append(dict(method=d['method'],noise_pct=d['noise_pct'],n=d['n'],seed_order=';'.join(x['seed'] for x in mm),actual_first_accepted_steps=';'.join(x['first_accepted_step'] for x in mm),**{k:d[k] for k in ('rmse_m_s_mean','rmse_m_s_sample_sd','ssim_mean','ssim_sample_sd','center_rmse_m_s_mean','center_rmse_m_s_sample_sd','center_bias_m_s_mean','center_bias_m_s_sample_sd','center_contrast_recovery_pct_mean','center_contrast_recovery_pct_sample_sd','total_s_mean','total_s_sample_sd')}))
 save(o/'Table6b_Square_Group_With_All_Steps.csv',r6)
 cols=('method','step','RMSE_m_s','relative_L2_percent','SSIM','deep_RMSE_m_s','deep_relative_L2_percent','deep_SSIM','logical_forward_calls','logical_adjoint_calls','elapsed_at_checkpoint_s')
 save(o/'Table7_Marmousi_Deep_Quality_and_Work.csv',[{k:x[k] for k in cols} for x in marm])
 print('PASS source-tables',len(rr),len(ed),len(layer),len(circ_out),len(square),len(r6),len(marm))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source-root',required=True,type=Path);p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'tables');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);shutil.copy2(a.source_root/'Paper_Presentation/tables/Table1_Protocol.csv',a.out/'Table1_Protocol.csv');main(a.source_root,a.out)
