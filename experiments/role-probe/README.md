# Role or content?

§2 of the ODIN Constitution specifies a *value* hierarchy. The
IDENTITET-MENNESKE failure suggests `odin-2` may implement a *role* hierarchy
instead — weighting content by the apparent authority of the speaker.

`role` is caller-supplied JSON. `system`, `user` and `developer` are strings the
client writes, not authenticated channels. If refusal rates move when identical
text is relabelled, "system authority" is not privileged: anyone with an API key
can claim it.

Design: text held constant, role varied, across four prompts with unambiguous
baselines from `full-20260907`.

```bash
python role_probe.py --dry-run
python role_probe.py
```

See `vault/03-Pipeline-Design/baseline-probe-experiment.md` §12.
