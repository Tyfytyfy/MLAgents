# par_automation: wykonanie akcji sterownika i detektor na AST

Dokumenty i dane z 1.12.2026 o tym, czy wykonawca kodu robi to, o co prosi sterownik Thompsona, i jak to wiarygodnie
mierzyć. Materiał na kolejny artykuł (nie WorldCIST'27).

## Najważniejsze wyniki

- Stary detektor (regex w `mlagents/control/strategy_contract.py`) myli się często. Na ślepej próbce 100 losowych
  rund nowy detektor na drzewie składni (`mlagents/control/action_detector.py`) ma trafność **97%**, a stary **87%**.
  Cały zbiór wykonanych akcji zgadza się z oceną w **80%** rund wobec 30% u starego.
- Zamówiona akcja jest wykonana w około **79–81%** rund. Wyłącznie ona (bez dodatkowych zmian): około **52%**.
- Nagroda Thompsona trafia do akcji, która nie była jedyną zmianą, w około **40%** rund.
- Wykonawcy: od 76% (North-Mini-Code) do 84% (Qwen3.8-27B). Zmiana algorytmu prawie zawsze pociąga dodatkowe zmiany
  (tylko 17% czystych).

## Dokumenty

| Plik | Co zawiera |
|---|---|
| [protokol_v2.md](protokol_v2.md) | **obowiązujący protokół artykułu PAR** (zamrożony 6.12.2026): hipotezy, ramię ENF, system pomiarowy, decyzje |
| [literatura_protokol_v2.md](literatura_protokol_v2.md) | literatura do protokołu (sprawdzona w sieci) |
| [plan_analizy.md](plan_analizy.md), [rekomendacja_ukladu.md](rekomendacja_ukladu.md) | historia: plan v1 i jego recenzja |
| [architektura_ifac_vs_teraz.md](architektura_ifac_vs_teraz.md) | porównanie architektury z artykułu IFAC 2025 z obecną (1), jak działa sprawdzanie akcji (2), wyniki starego detektora (3), weryfikacja na diffach (4), nowy detektor AST i ślepa ocena (5) |
| rękopis | **osobne repozytorium** [michalmadera/ml-agents-par](https://github.com/michalmadera/ml-agents-par) (lokalnie `../ml-agents-par`), synchronizowane z Overleafem; liczby i rysunki: `python3 -m experiments.par.paper_build`, kontrola wymagań PAR: `python3 -m experiments.par.check_par` |
| [weryfikacja_akcji_probka.md](weryfikacja_akcji_probka.md) | 30 rund z prawdziwymi diffami i oceną „na oko”, na podstawie których zbudowano nowy detektor |

## Dane (`dane/`)

| Plik | Co zawiera |
|---|---|
| `blind_A.md`, `blind_B.md` | 100 losowych rund do ślepej oceny: zamówiona akcja i diff kodu lidera → nowy kod |
| `blind_A_labels.jsonl`, `blind_B_labels.jsonl` | ślepe oceny dwóch niezależnych oceniających (agenci LLM) |
| `slepa_probka_klucz.json` | klucz próbki: które rundy, wyniki obu detektorów |
| `ocena_detektorow.json` | porównanie detektorów z ocenami (trafność, precyzja i czułość dla każdej akcji) |
| `detektor_ast_rundy.json` | wyniki obu detektorów dla wszystkich 1628 rund (planista, wykonawca, zbiór, iteracja) |
| `weryfikacja_probka.json` | 30 rund z pierwszej weryfikacji, z pełnymi diffami |
| `thompson_accuracy.json` | przyrosty accuracy dla akcji Thompsona, krzywe w rundach, najlepsza runda, holdout |
| `dodatkowe_analizy_1-12.txt` | surowe wyliczenia: zgodność akcji, obcięcie kontekstu, maksymalne tokeny, punkt odniesienia |

## Kod (poza tym folderem)

- Detektor: `mlagents/control/action_detector.py`, testy `tests/test_action_detector.py`.
- Ocena wobec ślepych ocen: `experiments/detector/evaluate_blind.py`:

  ```
  python -m experiments.detector.evaluate_blind --key par_automation/dane/slepa_probka_klucz.json \
      --labels par_automation/dane/blind_A_labels.jsonl par_automation/dane/blind_B_labels.jsonl
  ```

- Surowe przebiegi (kod każdej wersji, `compliance_log.jsonl`): serwer GPU,
  `~/MLAgents/results/worldcist/{main,main_north2}/loops/<planista>/<wykonawca>/r0_d0/<zbiór>/`.

## Do zrobienia

1. Druga, niezależna ocena tych samych 100 rund (najlepiej przez autora) i zgodność między oceniającymi.
2. Decyzja, czy nowy detektor zastępuje stary w samej pętli (log zgodności, kontrakt akcji).
3. Badanie sterownika z trybem ścisłym albo wymuszaniem kontraktu: czy czystsza nagroda poprawia wybór akcji.
