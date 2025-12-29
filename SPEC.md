# SPEC: 9-bus distribution economic dispatch (Python + Notebook)

Goal:
- Solve the 9-bus economic dispatch in the PDF using a random search algorithm (PSO).
- Decision variables:
  - Pg controllable buses: 1,3,5,6,8 (optionally include 9 if requested later)
  - Qg controllable buses: 1,9
- Objective: TotalCost = sum(Pg_i * C_i) (use the bid table in the PDF)
- Constraints:
  - DistFlow equalities (forward sweep, bus1 -> bus9): compute branch Pij,Qij, current^2, and bus voltages
  - Inequalities: bounds on Pg, Qg, Pij, Qij, and bus voltages
- Use per-unit conversion with S_base=10 kVA and V_base=380 V (so r/x in ohms become pu via Z_base).
- Use penalty method: obj = cost + w * penalty(violations)

Deliverables (generate these files):
1) dispatch/case.py
   - Store the 9-bus case data (loads, branch r/x, bids, bounds, base values)
   - Provide to_pu() utilities
2) dispatch/distflow.py
   - forward_sweep(decision, case) -> (U[1..9], Pbr[1..8], Qbr[1..8], I2[1..8])
   - numeric safety checks
3) dispatch/objective.py
   - cost(decision, case)
   - violations(decision, flows, case)
   - penalized_objective(...)
4) dispatch/pso.py
   - simple numpy-only PSO implementation
5) dispatch.ipynb
   - Cells:
     a) install/import, config (seed, w, pso params)
     b) load case, convert to pu, sanity prints
     c) forward_sweep demo + plots (voltage profile, branch flows)
     d) run PSO, plot best objective vs iteration
     e) print best Pg/Qg + constraint checks
     f) save outputs/results.json and outputs/*.csv and outputs/figs/*.png

Constraints:
- Python 3.10+, numpy, matplotlib (optional: pyyaml)
- Keep notebook clean, runnable top-to-bottom.
- Make sure the project runs without external services.
- 