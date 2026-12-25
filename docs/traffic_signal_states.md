# Traffic Signal States (8-State Design)

Every intersection (`J1` through `J6`) operates on a left-hand Indian traffic grid where each incoming road is a single `10.5 m` wide open strip with **12 controlled turning paths** (Left, Straight, and Right from each of the 4 directions: North, East, South, West).

Each signal controller chooses one of **8 signal states (`0` to `7`)** every `5 seconds`.

---

## 1. Summary of the 8 Signal States

| State ID | Screen Label | Internal Name | Who Gets Green | Who Stops on Red | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`0`** | **EW Thru+L** | `EW_through_left` | East & West **Left + Straight** | East & West Right turns, all of North & South | Moves main East–West traffic both ways at once |
| **`1`** | **NS Thru+L** | `NS_through_left` | North & South **Left + Straight** | North & South Right turns, all of East & West | Moves main North–South traffic both ways at once |
| **`2`** | **EW Right** | `EW_protected_right` | East **Right** (`G`) & West **Right** (`g` yield) | All Straight & Left, all of North & South | Clears East & West right-turning queues together |
| **`3`** | **NS Right** | `NS_protected_right` | South **Right** (`G`) & North **Right** (`g` yield) | All Straight & Left, all of East & West | Clears North & South right-turning queues together |
| **`4`** | **N ALL** | `N_all` | **North only:** Left + Straight + Right | All of East, South, and West | Drains a mixed North queue even if front-row blinkers conflict |
| **`5`** | **E ALL** | `E_all` | **East only:** Left + Straight + Right | All of North, South, and West | Drains a mixed East queue even if front-row blinkers conflict |
| **`6`** | **S ALL** | `S_all` | **South only:** Left + Straight + Right | All of North, East, and West | Drains a mixed South queue even if front-row blinkers conflict |
| **`7`** | **W ALL** | `W_all` | **West only:** Left + Straight + Right | All of North, East, and South | Drains a mixed West queue even if front-row blinkers conflict |

---

## 2. Why There Are Two Groups of Signal States

### Group A: Two-Way Paired States (`0`–`3`)
* **States `0` and `1` (`EW Thru+L`, `NS Thru+L`)** move opposite sides of the same road together (North + South, or East + West) for Straight and Left turns — doubling capacity when traffic isn't blocked by right-turners.
* **States `2` and `3` (`EW Right`, `NS Right`)** turn both opposing right turns green while stopping straight traffic.
* **Known Weakness Under Fixed-Time:** Fixed-Time only cycles `0 -> 1 -> 2 -> 3` (`20s, 20s, 10s, 10s`) and never uses `4`–`7`. Because States `2` and `3` let both opposite right turns go at the same time from a single wide open `10.5 m` strip (where drivers queue across all lateral positions), right-turning vehicles frequently cut across each other and collide (`97%` of Fixed-Time collisions happen in States `2` and `3`).

### Group B: Single-Approach All-Direction States (`4`–`7`)
* **States `4`, `5`, `6`, and `7` (`N ALL`, `E ALL`, `S ALL`, `W ALL`)** give green to **one full incoming road at a time** — letting Left, Straight, and Right from that approach move together while the other three approaches stay red.
* **Why they exist:** In non-lane Indian traffic, a vehicle on the left side of the road might be turning right while a bus next to it wants to go straight. Turning on all three movements for that single side clears the entire front row cleanly without side-by-side deadlocks, and gives ambulances on that road a clear path regardless of which blinkers are blocking them.

---

## 3. Exact 12-Lamp Mapping in [tls_phases.json](file:///E:/Smart_Traffic_india/sumo_net/tls_phases.json)

Every junction (`J1`–`J6`) uses the same 12-character signal string (`G` = full green, `g` = yield green, `y` = yellow, `r` = red):

* **Positions `0–2` (South approach):** `0 = Left`, `1 = Straight`, `2 = Right`
* **Positions `3–5` (East approach):** `3 = Left`, `4 = Straight`, `5 = Right`
* **Positions `6–8` (North approach):** `6 = Left`, `7 = Straight`, `8 = Right`
* **Positions `9–11` (West approach):** `9 = Left`, `10 = Straight`, `11 = Right`

| State ID | Signal String | Yellow Transition String | All-Red Clearance String |
| :--- | :--- | :--- | :--- |
| **`0` (`EW Thru+L`)** | `rrrGGrrrrGGr` | `rrryyrrrryyr` | `rrrrrrrrrrrr` |
| **`1` (`NS Thru+L`)** | `GGrrrrGGrrrr` | `yyrrrryyrrrr` | `rrrrrrrrrrrr` |
| **`2` (`EW Right`)** | `rrrrrGrrrrrg` | `rrrrryrrrrry` | `rrrrrrrrrrrr` |
| **`3` (`NS Right`)** | `rrGrrrrrgrrr` | `rryrrrrryrrr` | `rrrrrrrrrrrr` |
| **`4` (`N ALL`)** | `rrrrrrGGGrrr` | `rrrrrryyyrrr` | `rrrrrrrrrrrr` |
| **`5` (`E ALL`)** | `rrrGGGrrrrrr` | `rrryyyrrrrrr` | `rrrrrrrrrrrr` |
| **`6` (`S ALL`)** | `GGGrrrrrrrrr` | `yyyrrrrrrrrr` | `rrrrrrrrrrrr` |
| **`7` (`W ALL`)** | `rrrrrrrrrGGG` | `rrrrrrrrryyy` | `rrrrrrrrrrrr` |

In the 3D scene ([city.ts](file:///E:/Smart_Traffic_india/frontend/src/scene/city.ts#L698)), each gantry displays **two circular bulbs** (for Left and Straight) plus **one right-turn arrow** per approach, driven directly from that junction's 12-character signal string.

---

## 4. Timing & Switching Rules ([config.py](file:///E:/Smart_Traffic_india/env/config.py#L43-L49) & [traffic_env.py](file:///E:/Smart_Traffic_india/env/traffic_env.py#L463-L473))

* **Decision Step:** Controllers choose a target state every `5 s`.
* **Minimum Green (Normal Traffic):** `10 s` — once switched, a signal cannot switch again for `10 s` so buses and vehicle groups finish crossing safely instead of flickering.
* **Minimum Green (Emergency Priority):** `5 s` — when an ambulance requests priority on a junction, it only needs to hold the previous light for `5 s` before switching.
* **Maximum Green (Anti-Starvation):** `60 s` — if any normal signal state stays active for `60 s` (without emergency priority), it is forced to switch to another state so side streets are never starved indefinitely.
* **Configured Transition Sequence (`3 s` Yellow + `2 s` All-Red):**
  * Seconds `0–2`: `yellow_states` of the outgoing phase (`3 s`).
  * Seconds `3–4`: Designed for `all_red` (`"rrrrrrrrrrrr"`, `2 s`) to clear the junction box before the next green begins.
  * **Currently Observed Bug ([traffic_env.py](file:///E:/Smart_Traffic_india/env/traffic_env.py#L902-L908)):** Seconds `3–4` currently send the next state in lowercase `'g'` instead of `"rrrrrrrrrrrr"` and wait until after second `4` to update the phase number — causing `0 s` all-red clearance, cross-traffic collisions during transitions, and temporary label-vs-3D-light mismatches on the HUD.
