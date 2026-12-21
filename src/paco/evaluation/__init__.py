"""The chat's evaluation suite: scripted conversations (scenarios.py) played against PACo's server
in this process with the model PACo's settings name, on PAC's folders made from the stored test
profiles for each play (playing.py); each play checked on the tool calls the model asked for, its
answers and the runs it made (checks.py); each scenario's pass rate against its threshold and the
model's tokens reported (report.py). `paco-evaluate` runs it (__main__.py)."""
