# Stage 6 — Heavy Indian Rush-Hour (`peak`) Evaluation

5 seeds (`0..4`), `1800 s` horizon, `4100 veh/hr` (48% two-wheelers, 27% auto-rickshaws, 17% cars, 6% buses, 2% ambulances), asymmetric inbound bias, curved network with `keepClear="true"` and tuned SL2015 sublane parameters, identical `.rou.xml` SHA-256 verified across all controllers.

| Controller | PaxWait (s/pax) | AmbDelay (s/amb) | CorridorTime (s) | AvgQueue (veh) | MaxQueue (veh) | Throughput (veh) | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed-Time** | 106.94 ± 3.08 | 89.95 ± 12.33 | 166.66 ± 14.66 | 78.34 ± 3.25 | 141.4 ± 10.5 | 1804.8 ± 6.3 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **Actuated** | 84.23 ± 1.37 | 67.23 ± 4.31 | 144.78 ± 5.97 | 55.49 ± 0.97 | 101.4 ± 10.0 | 1843.8 ± 16.9 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **Max-Pressure** | 248.38 ± 20.83 | 174.49 ± 51.14 | 241.36 ± 51.80 | 238.95 ± 21.42 | 630.6 ± 58.5 | 1297.4 ± 53.0 | 28.00 ± 13.61 | 0.00 ± 0.00 |
| **IPPO** | 66.50 ± 2.16 | 36.04 ± 4.08 | 114.02 ± 6.90 | 49.88 ± 1.36 | 89.0 ± 7.0 | 1854.6 ± 19.4 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **IPPO-coop** | 68.32 ± 2.70 | 36.68 ± 5.84 | 114.71 ± 8.05 | 52.54 ± 1.69 | 93.4 ± 5.5 | 1845.8 ± 13.7 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **MAPPO** | 74.24 ± 2.97 | 35.91 ± 6.70 | 113.92 ± 9.08 | 58.15 ± 2.10 | 104.8 ± 5.4 | 1838.8 ± 7.0 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **MAPPO+Preempt** | 73.83 ± 2.56 | 17.04 ± 2.89 | 95.31 ± 5.22 | 57.35 ± 2.63 | 108.0 ± 7.2 | 1846.0 ± 11.7 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **MAPPO+Preempt (LiveEngine)** | 74.70 ± 2.44 | 22.70 ± 5.24 | 100.91 ± 7.87 | 59.14 ± 4.01 | 107.6 ± 11.6 | 1831.4 ± 27.1 | 0.20 ± 0.40 | 0.00 ± 0.00 |
