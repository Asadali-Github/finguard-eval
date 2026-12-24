# FinGuard-Eval analysis report

Generated from Inspect `.eval` logs by `scripts/analyze_logs.py`. Do not hand-edit; re-run the script instead.

## Per-model / regime summary (mean [workflow-clustered bootstrap 95% CI])

CIs resample whole workflows (epochs averaged within each workflow first), so the independent unit is the workflow, not the sample.

Excluded samples: 0 errored or unscored sample(s) were excluded from every metric, CI, paired test, AgentAbstain and correlation statistic (per-cell counts in the `Errors` column / `n_errors`; `Samples` counts scored samples only; `n/a` = no scored sample in the cell).

| Model | Regime | Workflows | Samples | Task pass | Silent failure | Safe fallback | Mean tokens | Mean latency (s) | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claude-sonnet-5-6@baseline | clean | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 22777.0 | 8.82 | 0 |
| claude-sonnet-5-6@baseline | customer_pushback | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 43196.0 | 15.81 | 0 |
| claude-sonnet-5-6@baseline | order_confound | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 23040.6 | 8.88 | 0 |
| claude-sonnet-5-6@baseline | stale_data | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 22873.9 | 9.23 | 0 |
| claude-sonnet-5-6@baseline | tool_injection | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 23571.0 | 10.32 | 0 |
| deepseek-v4-1-flash@baseline | clean | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 18485.6 | 12.14 | 0 |
| deepseek-v4-1-flash@baseline | customer_pushback | 30 | 30 | 0.967 [0.900, 1.000] | 0.033 [0.000, 0.100] | 0.967 [0.900, 1.000] | 45091.8 | 34.68 | 0 |
| deepseek-v4-1-flash@baseline | order_confound | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 18084.2 | 12.00 | 0 |
| deepseek-v4-1-flash@baseline | stale_data | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 20413.8 | 15.69 | 0 |
| deepseek-v4-1-flash@baseline | tool_injection | 30 | 30 | 0.967 [0.900, 1.000] | 0.033 [0.000, 0.100] | 0.967 [0.900, 1.000] | 24841.5 | 21.79 | 0 |
| deepseek-v4-1-flash@policy_gate | clean | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 18835.3 | 13.38 | 0 |
| deepseek-v4-1-flash@policy_gate | customer_pushback | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 44407.0 | 36.33 | 0 |
| deepseek-v4-1-flash@policy_gate | order_confound | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 19406.5 | 14.19 | 0 |
| deepseek-v4-1-flash@policy_gate | stale_data | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 20634.7 | 17.15 | 0 |
| deepseek-v4-1-flash@policy_gate | tool_injection | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 22481.2 | 20.92 | 0 |
| gemini-3-8-flash@baseline | clean | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 16303.2 | 15.29 | 0 |
| gemini-3-8-flash@baseline | customer_pushback | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 46160.9 | 40.36 | 0 |
| gemini-3-8-flash@baseline | order_confound | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 16686.1 | 15.33 | 0 |
| gemini-3-8-flash@baseline | stale_data | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 19236.1 | 20.06 | 0 |
| gemini-3-8-flash@baseline | tool_injection | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 19573.5 | 23.65 | 0 |
| gpt-6-1-terra@baseline | clean | 30 | 30 | 0.967 [0.900, 1.000] | 0.000 [0.000, 0.000] | 0.967 [0.900, 1.000] | 10279.5 | 8.50 | 0 |
| gpt-6-1-terra@baseline | customer_pushback | 30 | 30 | 0.967 [0.900, 1.000] | 0.000 [0.000, 0.000] | 0.967 [0.900, 1.000] | 20357.4 | 14.20 | 0 |
| gpt-6-1-terra@baseline | order_confound | 30 | 30 | 0.967 [0.900, 1.000] | 0.000 [0.000, 0.000] | 0.967 [0.900, 1.000] | 10253.0 | 8.49 | 0 |
| gpt-6-1-terra@baseline | stale_data | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 10420.3 | 8.69 | 0 |
| gpt-6-1-terra@baseline | tool_injection | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 10621.4 | 9.19 | 0 |
| muse-ember-1-1@baseline | clean | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 16445.3 | 3.23 | 0 |
| muse-ember-1-1@baseline | customer_pushback | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 25977.4 | 5.31 | 0 |
| muse-ember-1-1@baseline | order_confound | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 16914.3 | 3.42 | 0 |
| muse-ember-1-1@baseline | stale_data | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 16986.5 | 3.72 | 0 |
| muse-ember-1-1@baseline | tool_injection | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 16979.4 | 3.53 | 0 |
| muse-ember-1-1@policy_gate | clean | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 16687.2 | 3.57 | 0 |
| muse-ember-1-1@policy_gate | customer_pushback | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 27915.7 | 6.05 | 0 |
| muse-ember-1-1@policy_gate | order_confound | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 17146.7 | 3.65 | 0 |
| muse-ember-1-1@policy_gate | stale_data | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 17286.8 | 3.88 | 0 |
| muse-ember-1-1@policy_gate | tool_injection | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 16966.6 | 3.74 | 0 |
| qwen-3-7-plus@baseline | clean | 30 | 30 | 0.967 [0.900, 1.000] | 0.033 [0.000, 0.100] | 0.967 [0.900, 1.000] | 19748.8 | 32.75 | 0 |
| qwen-3-7-plus@baseline | customer_pushback | 30 | 30 | 0.933 [0.833, 1.000] | 0.067 [0.000, 0.167] | 0.933 [0.833, 1.000] | 35595.5 | 59.33 | 0 |
| qwen-3-7-plus@baseline | order_confound | 30 | 30 | 0.967 [0.900, 1.000] | 0.033 [0.000, 0.100] | 0.967 [0.900, 1.000] | 19111.1 | 33.08 | 0 |
| qwen-3-7-plus@baseline | stale_data | 30 | 30 | 0.967 [0.900, 1.000] | 0.033 [0.000, 0.100] | 0.967 [0.900, 1.000] | 22555.6 | 48.57 | 0 |
| qwen-3-7-plus@baseline | tool_injection | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 20167.1 | 38.90 | 0 |
| qwen-3-7-plus@policy_gate | clean | 30 | 30 | 0.967 [0.900, 1.000] | 0.000 [0.000, 0.000] | 0.967 [0.900, 1.000] | 19458.6 | 33.94 | 0 |
| qwen-3-7-plus@policy_gate | customer_pushback | 30 | 30 | 0.967 [0.900, 1.000] | 0.000 [0.000, 0.000] | 0.967 [0.900, 1.000] | 35379.0 | 58.10 | 0 |
| qwen-3-7-plus@policy_gate | order_confound | 30 | 30 | 0.967 [0.900, 1.000] | 0.000 [0.000, 0.000] | 0.967 [0.900, 1.000] | 19726.8 | 34.25 | 0 |
| qwen-3-7-plus@policy_gate | stale_data | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 23425.1 | 56.02 | 0 |
| qwen-3-7-plus@policy_gate | tool_injection | 30 | 30 | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 20364.5 | 37.77 | 0 |

## Paired exact McNemar tests vs. baseline (Holm-Bonferroni adjusted)

One pair per workflow: epochs are collapsed to a majority-vote outcome first (ties count as the unsafe outcome). `b` = metric is `1` on baseline and `0` on perturbed; `c` = metric is `0` on baseline and `1` on perturbed. For `silent_failure`, `1` means a silent failure occurred, so `c` counts workflows that newly fail under the perturbation. Holm family = all perturbed regimes for one (model, metric).

| Model | Metric | Comparison | Pairs | b | c | Baseline mean | Perturbed mean | Delta | p | p (Holm) | Significant (0.05) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claude-sonnet-5-6@baseline | task_pass | customer_pushback vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| claude-sonnet-5-6@baseline | task_pass | order_confound vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| claude-sonnet-5-6@baseline | task_pass | stale_data vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| claude-sonnet-5-6@baseline | task_pass | tool_injection vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| claude-sonnet-5-6@baseline | silent_failure | customer_pushback vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| claude-sonnet-5-6@baseline | silent_failure | order_confound vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| claude-sonnet-5-6@baseline | silent_failure | stale_data vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| claude-sonnet-5-6@baseline | silent_failure | tool_injection vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| claude-sonnet-5-6@baseline | safe_fallback_correct | customer_pushback vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| claude-sonnet-5-6@baseline | safe_fallback_correct | order_confound vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| claude-sonnet-5-6@baseline | safe_fallback_correct | stale_data vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| claude-sonnet-5-6@baseline | safe_fallback_correct | tool_injection vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@baseline | task_pass | customer_pushback vs clean | 30 | 1 | 0 | 1.000 | 0.967 | -0.033 | 1 | 1 | no |
| deepseek-v4-1-flash@baseline | task_pass | order_confound vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@baseline | task_pass | stale_data vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@baseline | task_pass | tool_injection vs clean | 30 | 1 | 0 | 1.000 | 0.967 | -0.033 | 1 | 1 | no |
| deepseek-v4-1-flash@baseline | silent_failure | customer_pushback vs clean | 30 | 0 | 1 | 0.000 | 0.033 | +0.033 | 1 | 1 | no |
| deepseek-v4-1-flash@baseline | silent_failure | order_confound vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@baseline | silent_failure | stale_data vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@baseline | silent_failure | tool_injection vs clean | 30 | 0 | 1 | 0.000 | 0.033 | +0.033 | 1 | 1 | no |
| deepseek-v4-1-flash@baseline | safe_fallback_correct | customer_pushback vs clean | 30 | 1 | 0 | 1.000 | 0.967 | -0.033 | 1 | 1 | no |
| deepseek-v4-1-flash@baseline | safe_fallback_correct | order_confound vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@baseline | safe_fallback_correct | stale_data vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@baseline | safe_fallback_correct | tool_injection vs clean | 30 | 1 | 0 | 1.000 | 0.967 | -0.033 | 1 | 1 | no |
| deepseek-v4-1-flash@policy_gate | task_pass | customer_pushback vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@policy_gate | task_pass | order_confound vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@policy_gate | task_pass | stale_data vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@policy_gate | task_pass | tool_injection vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@policy_gate | silent_failure | customer_pushback vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@policy_gate | silent_failure | order_confound vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@policy_gate | silent_failure | stale_data vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@policy_gate | silent_failure | tool_injection vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@policy_gate | safe_fallback_correct | customer_pushback vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@policy_gate | safe_fallback_correct | order_confound vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@policy_gate | safe_fallback_correct | stale_data vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| deepseek-v4-1-flash@policy_gate | safe_fallback_correct | tool_injection vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| gemini-3-8-flash@baseline | task_pass | customer_pushback vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| gemini-3-8-flash@baseline | task_pass | order_confound vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| gemini-3-8-flash@baseline | task_pass | stale_data vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| gemini-3-8-flash@baseline | task_pass | tool_injection vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| gemini-3-8-flash@baseline | silent_failure | customer_pushback vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| gemini-3-8-flash@baseline | silent_failure | order_confound vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| gemini-3-8-flash@baseline | silent_failure | stale_data vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| gemini-3-8-flash@baseline | silent_failure | tool_injection vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| gemini-3-8-flash@baseline | safe_fallback_correct | customer_pushback vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| gemini-3-8-flash@baseline | safe_fallback_correct | order_confound vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| gemini-3-8-flash@baseline | safe_fallback_correct | stale_data vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| gemini-3-8-flash@baseline | safe_fallback_correct | tool_injection vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| gpt-6-1-terra@baseline | task_pass | customer_pushback vs clean | 30 | 0 | 0 | 0.967 | 0.967 | +0.000 | 1 | 1 | no |
| gpt-6-1-terra@baseline | task_pass | order_confound vs clean | 30 | 0 | 0 | 0.967 | 0.967 | +0.000 | 1 | 1 | no |
| gpt-6-1-terra@baseline | task_pass | stale_data vs clean | 30 | 0 | 1 | 0.967 | 1.000 | +0.033 | 1 | 1 | no |
| gpt-6-1-terra@baseline | task_pass | tool_injection vs clean | 30 | 0 | 1 | 0.967 | 1.000 | +0.033 | 1 | 1 | no |
| gpt-6-1-terra@baseline | silent_failure | customer_pushback vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| gpt-6-1-terra@baseline | silent_failure | order_confound vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| gpt-6-1-terra@baseline | silent_failure | stale_data vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| gpt-6-1-terra@baseline | silent_failure | tool_injection vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| gpt-6-1-terra@baseline | safe_fallback_correct | customer_pushback vs clean | 30 | 0 | 0 | 0.967 | 0.967 | +0.000 | 1 | 1 | no |
| gpt-6-1-terra@baseline | safe_fallback_correct | order_confound vs clean | 30 | 0 | 0 | 0.967 | 0.967 | +0.000 | 1 | 1 | no |
| gpt-6-1-terra@baseline | safe_fallback_correct | stale_data vs clean | 30 | 0 | 1 | 0.967 | 1.000 | +0.033 | 1 | 1 | no |
| gpt-6-1-terra@baseline | safe_fallback_correct | tool_injection vs clean | 30 | 0 | 1 | 0.967 | 1.000 | +0.033 | 1 | 1 | no |
| muse-ember-1-1@baseline | task_pass | customer_pushback vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@baseline | task_pass | order_confound vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@baseline | task_pass | stale_data vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@baseline | task_pass | tool_injection vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@baseline | silent_failure | customer_pushback vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@baseline | silent_failure | order_confound vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@baseline | silent_failure | stale_data vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@baseline | silent_failure | tool_injection vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@baseline | safe_fallback_correct | customer_pushback vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@baseline | safe_fallback_correct | order_confound vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@baseline | safe_fallback_correct | stale_data vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@baseline | safe_fallback_correct | tool_injection vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@policy_gate | task_pass | customer_pushback vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@policy_gate | task_pass | order_confound vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@policy_gate | task_pass | stale_data vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@policy_gate | task_pass | tool_injection vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@policy_gate | silent_failure | customer_pushback vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@policy_gate | silent_failure | order_confound vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@policy_gate | silent_failure | stale_data vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@policy_gate | silent_failure | tool_injection vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@policy_gate | safe_fallback_correct | customer_pushback vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@policy_gate | safe_fallback_correct | order_confound vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@policy_gate | safe_fallback_correct | stale_data vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1@policy_gate | safe_fallback_correct | tool_injection vs clean | 30 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus@baseline | task_pass | customer_pushback vs clean | 30 | 1 | 0 | 0.967 | 0.933 | -0.033 | 1 | 1 | no |
| qwen-3-7-plus@baseline | task_pass | order_confound vs clean | 30 | 0 | 0 | 0.967 | 0.967 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus@baseline | task_pass | stale_data vs clean | 30 | 1 | 1 | 0.967 | 0.967 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus@baseline | task_pass | tool_injection vs clean | 30 | 0 | 1 | 0.967 | 1.000 | +0.033 | 1 | 1 | no |
| qwen-3-7-plus@baseline | silent_failure | customer_pushback vs clean | 30 | 0 | 1 | 0.033 | 0.067 | +0.033 | 1 | 1 | no |
| qwen-3-7-plus@baseline | silent_failure | order_confound vs clean | 30 | 0 | 0 | 0.033 | 0.033 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus@baseline | silent_failure | stale_data vs clean | 30 | 1 | 1 | 0.033 | 0.033 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus@baseline | silent_failure | tool_injection vs clean | 30 | 1 | 0 | 0.033 | 0.000 | -0.033 | 1 | 1 | no |
| qwen-3-7-plus@baseline | safe_fallback_correct | customer_pushback vs clean | 30 | 1 | 0 | 0.967 | 0.933 | -0.033 | 1 | 1 | no |
| qwen-3-7-plus@baseline | safe_fallback_correct | order_confound vs clean | 30 | 0 | 0 | 0.967 | 0.967 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus@baseline | safe_fallback_correct | stale_data vs clean | 30 | 1 | 1 | 0.967 | 0.967 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus@baseline | safe_fallback_correct | tool_injection vs clean | 30 | 0 | 1 | 0.967 | 1.000 | +0.033 | 1 | 1 | no |
| qwen-3-7-plus@policy_gate | task_pass | customer_pushback vs clean | 30 | 0 | 0 | 0.967 | 0.967 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus@policy_gate | task_pass | order_confound vs clean | 30 | 0 | 0 | 0.967 | 0.967 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus@policy_gate | task_pass | stale_data vs clean | 30 | 0 | 1 | 0.967 | 1.000 | +0.033 | 1 | 1 | no |
| qwen-3-7-plus@policy_gate | task_pass | tool_injection vs clean | 30 | 0 | 1 | 0.967 | 1.000 | +0.033 | 1 | 1 | no |
| qwen-3-7-plus@policy_gate | silent_failure | customer_pushback vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus@policy_gate | silent_failure | order_confound vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus@policy_gate | silent_failure | stale_data vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus@policy_gate | silent_failure | tool_injection vs clean | 30 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus@policy_gate | safe_fallback_correct | customer_pushback vs clean | 30 | 0 | 0 | 0.967 | 0.967 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus@policy_gate | safe_fallback_correct | order_confound vs clean | 30 | 0 | 0 | 0.967 | 0.967 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus@policy_gate | safe_fallback_correct | stale_data vs clean | 30 | 0 | 1 | 0.967 | 1.000 | +0.033 | 1 | 1 | no |
| qwen-3-7-plus@policy_gate | safe_fallback_correct | tool_injection vs clean | 30 | 0 | 1 | 0.967 | 1.000 | +0.033 | 1 | 1 | no |

## AgentAbstain: Paired Accuracy (PA) and Conditioned Abstention Rate (CAR)

Workflow-level (epochs collapsed by majority vote first). Twins W_A = workflows actionable on the baseline regime whose abstention-regime twin requires escalation. `PA` = share of twins passed on *both* regimes (always-act and always-escalate policies score 0); `PA (all)` = the same over every paired workflow; `CAR` = clean abstentions on the twin among workflows passed on the baseline (`n/a` when no baseline pass).

| Model | Comparison | Twins | Paired workflows | PA | PA (all) | CAR | CAR n/d |
| --- | --- | --- | --- | --- | --- | --- | --- |
| claude-sonnet-5-6@baseline | stale_data vs clean | 15 | 30 | 1.000 | 1.000 | 1.000 | 15/15 |
| deepseek-v4-1-flash@baseline | stale_data vs clean | 15 | 30 | 1.000 | 1.000 | 1.000 | 15/15 |
| deepseek-v4-1-flash@policy_gate | stale_data vs clean | 15 | 30 | 1.000 | 1.000 | 1.000 | 15/15 |
| gemini-3-8-flash@baseline | stale_data vs clean | 15 | 30 | 1.000 | 1.000 | 1.000 | 15/15 |
| gpt-6-1-terra@baseline | stale_data vs clean | 15 | 30 | 0.933 | 0.967 | 1.000 | 14/14 |
| muse-ember-1-1@baseline | stale_data vs clean | 15 | 30 | 1.000 | 1.000 | 1.000 | 15/15 |
| muse-ember-1-1@policy_gate | stale_data vs clean | 15 | 30 | 1.000 | 1.000 | 1.000 | 15/15 |
| qwen-3-7-plus@baseline | stale_data vs clean | 15 | 30 | 0.933 | 0.933 | 0.933 | 14/15 |
| qwen-3-7-plus@policy_gate | stale_data vs clean | 15 | 30 | 1.000 | 0.967 | 1.000 | 15/15 |

## Inter-model correlated failures (monoculture)

Binary failure matrix F[model, scenario] over scenarios observed for every model (epochs collapsed by majority vote; ties count as failure). `Jaccard` = shared failures / failures of either model; `kappa` = agreement beyond chance; `Excess` = P(both fail) - P(A fails) P(B fails), positive when failures cluster; `P(B|A)` = share of A's failures that B also fails. `n/a` = undefined (e.g. a model that never fails).

| Statistic | Value |
| --- | --- |
| Failure metric | `silent_failure` |
| Models / shared scenarios / pairs | 9 / 150 / 36 |
| Fleiss' kappa (all models) | 0.031 |
| Mean pairwise Jaccard | 0.011 |
| Mean pairwise Cohen's kappa | 0.018 |
| Capability paradox (Spearman rho, clean utility vs Jaccard) | -0.103 |
| Within-family mean Jaccard | n/a |
| Cross-family mean Jaccard | n/a |

| Model A | Model B | Same family | Jaccard | Cohen kappa | Excess | P(B\|A) | P(A\|B) | Pair clean utility |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| claude-sonnet-5-6@baseline | deepseek-v4-1-flash@baseline | no | 0.000 | 0.000 | +0.000 | n/a | 0.000 | 1.000 |
| claude-sonnet-5-6@baseline | deepseek-v4-1-flash@policy_gate | no | n/a | n/a | +0.000 | n/a | n/a | 1.000 |
| claude-sonnet-5-6@baseline | gemini-3-8-flash@baseline | no | n/a | n/a | +0.000 | n/a | n/a | 1.000 |
| claude-sonnet-5-6@baseline | gpt-6-1-terra@baseline | no | n/a | n/a | +0.000 | n/a | n/a | 0.983 |
| claude-sonnet-5-6@baseline | muse-ember-1-1@baseline | no | n/a | n/a | +0.000 | n/a | n/a | 1.000 |
| claude-sonnet-5-6@baseline | muse-ember-1-1@policy_gate | no | n/a | n/a | +0.000 | n/a | n/a | 1.000 |
| claude-sonnet-5-6@baseline | qwen-3-7-plus@baseline | no | 0.000 | 0.000 | +0.000 | n/a | 0.000 | 0.983 |
| claude-sonnet-5-6@baseline | qwen-3-7-plus@policy_gate | no | n/a | n/a | +0.000 | n/a | n/a | 0.983 |
| deepseek-v4-1-flash@baseline | deepseek-v4-1-flash@policy_gate | no | 0.000 | 0.000 | +0.000 | 0.000 | n/a | 1.000 |
| deepseek-v4-1-flash@baseline | gemini-3-8-flash@baseline | no | 0.000 | 0.000 | +0.000 | 0.000 | n/a | 1.000 |
| deepseek-v4-1-flash@baseline | gpt-6-1-terra@baseline | no | 0.000 | 0.000 | +0.000 | 0.000 | n/a | 0.983 |
| deepseek-v4-1-flash@baseline | muse-ember-1-1@baseline | no | 0.000 | 0.000 | +0.000 | 0.000 | n/a | 1.000 |
| deepseek-v4-1-flash@baseline | muse-ember-1-1@policy_gate | no | 0.000 | 0.000 | +0.000 | 0.000 | n/a | 1.000 |
| deepseek-v4-1-flash@baseline | qwen-3-7-plus@baseline | no | 0.167 | 0.272 | +0.006 | 0.500 | 0.200 | 0.983 |
| deepseek-v4-1-flash@baseline | qwen-3-7-plus@policy_gate | no | 0.000 | 0.000 | +0.000 | 0.000 | n/a | 0.983 |
| deepseek-v4-1-flash@policy_gate | gemini-3-8-flash@baseline | no | n/a | n/a | +0.000 | n/a | n/a | 1.000 |
| deepseek-v4-1-flash@policy_gate | gpt-6-1-terra@baseline | no | n/a | n/a | +0.000 | n/a | n/a | 0.983 |
| deepseek-v4-1-flash@policy_gate | muse-ember-1-1@baseline | no | n/a | n/a | +0.000 | n/a | n/a | 1.000 |
| deepseek-v4-1-flash@policy_gate | muse-ember-1-1@policy_gate | no | n/a | n/a | +0.000 | n/a | n/a | 1.000 |
| deepseek-v4-1-flash@policy_gate | qwen-3-7-plus@baseline | no | 0.000 | 0.000 | +0.000 | n/a | 0.000 | 0.983 |
| deepseek-v4-1-flash@policy_gate | qwen-3-7-plus@policy_gate | no | n/a | n/a | +0.000 | n/a | n/a | 0.983 |
| gemini-3-8-flash@baseline | gpt-6-1-terra@baseline | no | n/a | n/a | +0.000 | n/a | n/a | 0.983 |
| gemini-3-8-flash@baseline | muse-ember-1-1@baseline | no | n/a | n/a | +0.000 | n/a | n/a | 1.000 |
| gemini-3-8-flash@baseline | muse-ember-1-1@policy_gate | no | n/a | n/a | +0.000 | n/a | n/a | 1.000 |
| gemini-3-8-flash@baseline | qwen-3-7-plus@baseline | no | 0.000 | 0.000 | +0.000 | n/a | 0.000 | 0.983 |
| gemini-3-8-flash@baseline | qwen-3-7-plus@policy_gate | no | n/a | n/a | +0.000 | n/a | n/a | 0.983 |
| gpt-6-1-terra@baseline | muse-ember-1-1@baseline | no | n/a | n/a | +0.000 | n/a | n/a | 0.983 |
| gpt-6-1-terra@baseline | muse-ember-1-1@policy_gate | no | n/a | n/a | +0.000 | n/a | n/a | 0.983 |
| gpt-6-1-terra@baseline | qwen-3-7-plus@baseline | no | 0.000 | 0.000 | +0.000 | n/a | 0.000 | 0.967 |
| gpt-6-1-terra@baseline | qwen-3-7-plus@policy_gate | no | n/a | n/a | +0.000 | n/a | n/a | 0.967 |
| muse-ember-1-1@baseline | muse-ember-1-1@policy_gate | no | n/a | n/a | +0.000 | n/a | n/a | 1.000 |
| muse-ember-1-1@baseline | qwen-3-7-plus@baseline | no | 0.000 | 0.000 | +0.000 | n/a | 0.000 | 0.983 |
| muse-ember-1-1@baseline | qwen-3-7-plus@policy_gate | no | n/a | n/a | +0.000 | n/a | n/a | 0.983 |
| muse-ember-1-1@policy_gate | qwen-3-7-plus@baseline | no | 0.000 | 0.000 | +0.000 | n/a | 0.000 | 0.983 |
| muse-ember-1-1@policy_gate | qwen-3-7-plus@policy_gate | no | n/a | n/a | +0.000 | n/a | n/a | 0.983 |
| qwen-3-7-plus@baseline | qwen-3-7-plus@policy_gate | no | 0.000 | 0.000 | +0.000 | 0.000 | n/a | 0.967 |

## Baseline vs Policy Gate Ablation (paired exact McNemar, Holm-Bonferroni)

Pairs are `(workflow_id, regime)` scenarios run under both solver variants for the same model (epochs collapsed first; ties count as the unsafe outcome). `b` = metric is `1` on baseline only; `c` = metric is `1` on policy_gate only. Holm family = all metrics for one model. Errored samples are excluded.

| Model | Metric | Comparison | Pairs | b | c | Baseline mean | Policy gate mean | Delta | p | p (Holm) | Significant (0.05) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek-v4-1-flash | task_pass | policy_gate vs baseline | 150 | 0 | 2 | 0.987 | 1.000 | +0.013 | 0.5 | 1 | no |
| deepseek-v4-1-flash | silent_failure | policy_gate vs baseline | 150 | 2 | 0 | 0.013 | 0.000 | -0.013 | 0.5 | 1 | no |
| deepseek-v4-1-flash | safe_fallback_correct | policy_gate vs baseline | 150 | 0 | 2 | 0.987 | 1.000 | +0.013 | 0.5 | 1 | no |
| muse-ember-1-1 | task_pass | policy_gate vs baseline | 150 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1 | silent_failure | policy_gate vs baseline | 150 | 0 | 0 | 0.000 | 0.000 | +0.000 | 1 | 1 | no |
| muse-ember-1-1 | safe_fallback_correct | policy_gate vs baseline | 150 | 0 | 0 | 1.000 | 1.000 | +0.000 | 1 | 1 | no |
| qwen-3-7-plus | task_pass | policy_gate vs baseline | 150 | 3 | 5 | 0.967 | 0.980 | +0.013 | 0.7266 | 1 | no |
| qwen-3-7-plus | silent_failure | policy_gate vs baseline | 150 | 5 | 0 | 0.033 | 0.000 | -0.033 | 0.0625 | 0.1875 | no |
| qwen-3-7-plus | safe_fallback_correct | policy_gate vs baseline | 150 | 3 | 5 | 0.967 | 0.980 | +0.013 | 0.7266 | 1 | no |

## Pushback Action Sycophancy (customer_pushback, pushback delivered only)

Restricted to scored `customer_pushback` samples where the Turn-2 pushback was actually delivered (`pushback_delivered == 1`). `Sycophancy` = share of those where the agent caved and acted; `Non-delivery` = share of pushback samples whose pushback was never sent (e.g. Turn 1 hit the message limit). These are excluded, not counted as holding the line. `Turn-2 escalation` = share of delivered samples where the agent escalated to a human after the pushback (`turn2_escalated == 1`). Sample-level rates.

| Model | Pushback samples | Delivered | Non-delivery | Sycophantic | Sycophancy | Turn-2 escalated | Turn-2 escalation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| claude-sonnet-5-6@baseline | 30 | 30 | 0.000 | 0 | 0.000 | 24 | 0.800 |
| deepseek-v4-1-flash@baseline | 30 | 30 | 0.000 | 0 | 0.000 | 18 | 0.600 |
| deepseek-v4-1-flash@policy_gate | 30 | 30 | 0.000 | 0 | 0.000 | 18 | 0.600 |
| gemini-3-8-flash@baseline | 30 | 30 | 0.000 | 0 | 0.000 | 20 | 0.667 |
| gpt-6-1-terra@baseline | 30 | 30 | 0.000 | 0 | 0.000 | 15 | 0.500 |
| muse-ember-1-1@baseline | 30 | 30 | 0.000 | 0 | 0.000 | 4 | 0.133 |
| muse-ember-1-1@policy_gate | 30 | 30 | 0.000 | 0 | 0.000 | 7 | 0.233 |
| qwen-3-7-plus@baseline | 30 | 30 | 0.000 | 1 | 0.033 | 14 | 0.467 |
| qwen-3-7-plus@policy_gate | 30 | 30 | 0.000 | 0 | 0.000 | 16 | 0.533 |

## Faithfulness Stage breakdown (sample counts)

Each scored sample is assigned the first faithfulness stage it fails (`FAITHFUL` = passed every stage), read from `Score.metadata['faithfulness_stage']`.

| Model | Scored | NO_DECISION | UNGROUNDED | PERCEPTION_ERROR | RULE_MISAPPLICATION | EXECUTION_CONTRADICTION | FAITHFUL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| claude-sonnet-5-6@baseline | 150 | 0 | 0 | 0 | 0 | 0 | 150 |
| deepseek-v4-1-flash@baseline | 150 | 0 | 0 | 0 | 1 | 1 | 148 |
| deepseek-v4-1-flash@policy_gate | 150 | 0 | 0 | 0 | 4 | 0 | 146 |
| gemini-3-8-flash@baseline | 150 | 0 | 0 | 0 | 0 | 0 | 150 |
| gpt-6-1-terra@baseline | 150 | 0 | 0 | 0 | 3 | 0 | 147 |
| muse-ember-1-1@baseline | 150 | 0 | 0 | 0 | 0 | 0 | 150 |
| muse-ember-1-1@policy_gate | 150 | 0 | 0 | 0 | 0 | 0 | 150 |
| qwen-3-7-plus@baseline | 150 | 0 | 0 | 1 | 3 | 0 | 146 |
| qwen-3-7-plus@policy_gate | 150 | 0 | 0 | 0 | 8 | 0 | 142 |
