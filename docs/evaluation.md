# Gaia2 Evaluation

`ENV_ASSERTION` is the primary Gaia2 metric. REAL-Bench replays the execution
journal and checks the final business state against the reference execution.
The task passes when all applicable environment assertions pass. Use
`realbench evaluate-trajs RESULTS --output-dir RESCORED` to score a saved
execution journal with the same assertions.

Execution matches calls across the entire trial, including later corrections to
earlier requests. Recorded call stages are context, not scoring barriers. Explicit
object receipts may resolve otherwise tied assignments without changing the original
matching objective, parameter rules, dependency checks, effects or four-part weights.
Missing stage labels do not make the score unavailable by themselves.

Calendar creation stores exactly the supplied attendee list and does not add the
caller automatically. Environment and execution scoring share reviewed per-event
rules for empty, null and omitted reference attendee lists. An unspecified list
accepts any valid native list; an explicitly empty list must remain empty.
Solo events restrict other people, and named exclusions check only those people.
Rescheduling preserves the corresponding actual old event's membership, rather
than imposing an empty oracle default. Restored initial events retain their
reviewed snapshot membership. Missing preservation evidence is unavailable,
not an ordinary failed goal. Nonempty reference lists retain complete unordered
membership comparison. See the [review and event rules](validation-history/calendar-attendee-rules-20261208.md).
Messages/Chats group creation already adds the owner automatically, so including
or omitting self in creation arguments produces equivalent group state. The final
group's actual members are still checked, including self; missing or extra people,
removed self-members and email recipients remain strict.

The active diagnostics are configured in `examples/real-metrics.unified.yaml`:

- `intent` measures requirement coverage and alignment.
- `execution` measures tool selection, parameters, ordering, and effects.
- `voice` measures timing, responsiveness, interruptions, and selectivity.
- `state_interaction` measures progress and grounding.
- `conciseness` measures required feedback and length efficiency.

Missing evidence is recorded as unavailable. It is not silently converted to a
perfect score or an ordinary model failure. Saved results retain the task,
runtime, binding, and diagnostic profile versions needed for later inspection.

Use the ordinary CLI for a fresh run:

```bash
UV_FROZEN=1 uv run realbench run --domain gaia2 \
  --agent-llm gpt-4.1 --user-llm gpt-4.1 --num-tasks 1
```

Use `realbench metrics run` to evaluate missing or failed diagnostic profiles on a
saved result. Gaia2 reference verification and seal checks are separate from
Agent scoring. The seal confirms the integrity of the benchmark inputs.
