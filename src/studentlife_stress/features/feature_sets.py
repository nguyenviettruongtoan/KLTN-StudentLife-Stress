COMPACT_DAILY = [
 'ema_stress__severity_median','ema_stress__responses',
 'ema_sleep__hours_known_mean','ema_sleep__hours_lt3_fraction',
 'activity__state_0_observed_fraction','activity__state_1_observed_fraction','activity__state_2_observed_fraction',
 'audio__state_0_observed_fraction','audio__state_1_observed_fraction','audio__state_2_observed_fraction',
 'conversation__completed_count','conversation__completed_duration_sum_s',
 'phonelock__completed_count','phonelock__completed_duration_sum_s',
 'phonecharge__completed_count','phonecharge__completed_duration_sum_s',
 'dark__completed_duration_sum_s','app_usage__unique_packages','app_usage__night_observation_fraction']
COMPACT = [c+'__7d_'+stat for c in COMPACT_DAILY for stat in ['mean','std','observed_days']]+['history_observed_days']

def subset_columns(X,name):
 if name=='full':return list(X)
 if name=='full_no_baseline':return [c for c in X if not c.startswith('baseline_')]
 if name=='compact':return COMPACT
 if name=='stress_only':return [c for c in COMPACT if c.startswith('ema_stress__')]
 if name=='stress_sleep':return [c for c in COMPACT if c.startswith(('ema_stress__','ema_sleep__'))]
 if name=='compact_no_audio':return [c for c in COMPACT if not c.startswith('audio__')]
 if name=='compact_no_stress':return [c for c in COMPACT if not c.startswith('ema_stress__')]
 raise ValueError(name)

