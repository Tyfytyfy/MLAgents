# Skrypty doraźne z serwera GPU (WorldCIST'27 i PAR)

Kopie skryptów uruchamianych bezpośrednio na VM (katalog domowy), przeniesione 5.12.2026, żeby liczby
w `par_automation/` i `docs/worldcist/` dało się odtworzyć. Pisane pod układ katalogów na serwerze
(`~/MLAgents/results/worldcist/...`, kontener `mlagents`), nie jako moduły pakietu.

| Plik | Co robi |
|---|---|
| `wc_run.sh`, `wc_main.sh`, `wc_main2.sh` | kolejki przebiegów głównych WorldCIST (runda 1 i 2) |
| `wc_holdout.sh` | scalenie z powtórką North (`merge_rerun`) i ocena potoków na holdoucie |
| `wc_repeat.sh`, `wc_repeat2.sh` | powtarzalność: 5 modeli na przekątnej, 6 zbiorów (s0), draws 1–3 przy zamrożonym planie, wynik w `repeat_par` |
| `wc_plan_parse.py`, `wc_plan_target.py` | stary a nowy parser JSON na odpowiedziach planistów i agenta celu (wrażliwość na parser) |
| `wc_ctx.py`, `wc_ratio.py`, `wc_trunc.py` | tokeny wejścia/wyjścia, znaki na token, obcięcie kontekstu i odpowiedzi (`events.jsonl`) |
| `wc_comp.py`, `wc_exec.py` | zgodność akcji sterownika i ich wykonanie (stary detektor regex) |
| `wc_verify.py`, `showdiff.py` | próbka 30 rund z diffami do ręcznej weryfikacji |
| `mkblind.py` | losowanie ślepej próbki 100 rund |
| `wc_rerun.py` | detektor AST na rundach z `compliance_log.jsonl` (North fold 1 z powtórki) |
| `wc_thacc.py` | przyrost accuracy dla akcji Thompsona, krzywe w rundach (`thompson_accuracy.json`) |
| `wc_action_detector.py` | kopia detektora AST + przebieg po wszystkich rundach (`detektor_ast_rundy.json`); wersja kanoniczna: `mlagents/control/action_detector.py` |
| `wc_tokens.py` | tokeny wykonawcy na udany potok (`docs/worldcist/uzupelnienia_5_12.md`) |
