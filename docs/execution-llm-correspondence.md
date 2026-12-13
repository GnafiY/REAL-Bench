# Optional LLM execution correspondence review

Enable `execution_correspondence.enabled` in the metrics YAML to review ambiguous
program matches after deterministic object binding and before the existing four
execution measures. The default is disabled. The request uses the **execution**
judge model and shares the trial's diagnostic request budget. This changes only
correspondence evidence, not tool, parameter, order or effect scoring definitions.

The input contains all source-stage requests, delivered user/assistant history,
delegations, reference and actual WRITE operations, program candidate sets and
fixed anchors. Actual results, relevant initial user identities and recorded
shopping transaction state are factual evidence. No score is sent to the model.
Stage labels describe when a request or operation occurred; they do not forbid
later work from satisfying an earlier requirement. History is neither truncated
nor summarized: over-limit input falls back to program matching.

The reviewer may confirm only some targets or abstain on all. Every confirmation
must cite an exact quote from an existing evidence source. Code validates IDs,
tool/application identity, one-to-one assignment, original candidates, fixed
anchors and a feasible complete assignment. Equally correct repeated calls must
remain ambiguous. Identical empty checkout arguments are distinguished by real
cart contents; different returned IDs or later cancellations alone cannot
distinguish equivalent repeated orders. The matcher verifies that new constraints preserve
its original objective; object bindings and calendar preservation checks are
recomputed. Any failed validation restores the original result atomically.

`joint_alternatives` records complete competing call-graph hypotheses for audit.
They are **not** flattened into independent candidate lists or applied as a
score-changing constraint. The current scorer cannot represent arbitrary joint
alternatives, so these cases retain their original interval. This conservative
limitation applies to all call graphs, not just shopping.

```yaml
execution_correspondence:
  enabled: true
  timeout_seconds: 120
  total_timeout_seconds: 245
  max_retries: 1
  retry_delay_seconds: 1
  max_characters: 200000
  max_output_tokens: 24000
```

Each request has an SDK timeout and an independent outer deadline.
The SDK deadline is slightly earlier (up to five seconds) to leave time for a
completed timeout to return before the outer deadline, allowing a safe retry.
SDK retries
and structured-response retries are disabled here so attempts cannot multiply.
Completed transport timeouts, transient connection/provider errors and invalid
output can retry once; validation retries include the concrete rejection reason.
Authentication errors and exhausted budgets fall back immediately. If the outer
deadline expires while the provider thread is still running, it is fenced from
publishing late results and **no overlapping retry** is launched. A daemon worker
cannot prevent benchmark shutdown. All attempts share the total wall-time budget.
Provider code, HTTP status, request ID, retry-after and sanitized cause-chain details
are retained in the attempt record and `llm_correspondence.last_error`. A completed
provider/validation failure keeps its original audit status rather than being
rewritten as an expired timeout. Retry-after is honored only when it fits within
the remaining total budget; otherwise the reviewer falls back without another call.
The bounded model method re-raises the original completed exception unchanged to the
review boundary; the review boundary records its sanitized details and returns the
unchanged program match on failure, so scoring retains the existing fail-open behavior.

The execution result includes `llm_correspondence` with status, accepted response,
attempt errors, confirmed count and elapsed time. Full input, response/cache and
request attempts are saved beside other diagnostic requests in
`requests/execution_correspondence/`. Status is `disabled`, `not_needed`, `applied`,
`abstained` or `fallback`. An unavailable reviewer never makes execution scoring
unavailable and never forces a definite score.

Validation includes the existing Gaia2 email, calendar, identity, dependency and
matching tests plus injected failures at the review boundary. A replay of three
saved cross-stage trials through the production hook narrowed their execution
intervals (0054: 50.64–57.52 to 52.52; 0076: 79.55–83.84 to 83.84; 0140:
51.03–52.14 to 52.14). A fresh DS review of the full 0054 history independently
confirmed three correspondences in one 42-second request and reproduced 52.52.
These are small validation samples, not a benchmark-wide accuracy estimate.
