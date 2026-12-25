# Smart Traffic Control System — Features Overview

This document explains every traffic sensing, coordination, emergency-priority, and safety feature built into the system in plain, everyday English.

---

## 1. What Each Intersection Sees Locally (Road & Spatial Vision)

1. **Three Distance Zones (`0–25 m`, `25–75 m`, `75–150 m`):**
   Each incoming road is watched in three bands moving backward from the stop line. Instead of counting every vehicle as equal, the system weights **people on board** (for example, a 40-passenger bus counts much more than a 2-person car), alongside how full that stretch of road is and how fast traffic is flowing.

2. **Left-to-Right Road Grid (Spatial Locality):**
   Each wide `10.5 m` road is divided into **4 left-to-right strips** across the 3 distance zones (`12` grid cells per approach). This lets the signal see *where across the road width* vehicles are standing — such as two-wheelers squeezing along the edges or a wide bus blocking the middle.

3. **Front-Row Blinker Reading (`0–12 m` and `0–25 m`):**
   Near the stop line, the system watches which vehicles have their **Left, Straight, or Right blinkers on**, and *which of the 4 left-to-right strips* those blinkers occupy. It never peeks at a vehicle's faraway future trip across the city — it reacts strictly to live turn signals right at the intersection.

4. **Vehicle Mix & Front-Row Bottleneck Detection:**
   The system tracks the share of two-wheelers, auto-rickshaws, cars, and buses on each approach, counts how many bikes are packed at the very front (`0–12 m`), detects if a **stopped bus is blocking across the width of the road**, and measures how far back a stalled tail reaches.

5. **Queue Clearance Time Forecaster:**
   Using live front-row traffic density, vehicle sizes, and turn directions, the system estimates **how many seconds it will take** for halted vehicles at the stop line to drain through once the light turns green.

6. **Downstream Exit Check:**
   Each intersection monitors how full the exit roads leading *out* of it are, so it knows immediately when an outgoing street is backed up and won't accept more cars.

7. **Signal Timing Memory:**
   Each intersection tracks which green light is currently active, how many seconds it has stayed green, and whether the minimum safe green duration has finished.

---

## 2. How the 6 Intersections Work Together (Teamwork & Coordination)

1. **Live Next-Door Awareness:**
   Every intersection sees what lights its North, East, South, and West neighbor intersections are showing right now, how long they have held those lights, how many passengers are heading toward it along each connecting street, and if an ambulance is coming from a neighbor.

2. **Recent Neighbor Trend Memory & Focus:**
   Each intersection keeps a short memory of the last 3 updates from its 4 neighbors and automatically focuses more closely on whichever neighbor is currently sending the heaviest wave of vehicles or congestion its way.

3. **Anti-Spillback Coordination:**
   Before opening a green light, an intersection factors in whether the downstream street leading into the next intersection is already full (`85%+`), preventing intersections from pushing cars into a deadlocked box.

4. **Shared Scoring ("Don't Dump Jams Next Door"):**
   During learning, an intersection isn't graded only on emptying its own road. Its score blends its own traffic relief with how smoothly its neighboring intersections are flowing — discouraging selfish moves that clear one corner only to flood the next block.

5. **City-Wide Practice Coach:**
   While learning, a city-wide overview watches all 6 intersections and all 14 connecting roads at once to teach intersections how each timing choice affects the entire street grid — while in live operation, every intersection still runs quickly using local and neighbor sensors.

6. **Upstream-to-Downstream Ambulance Handoffs:**
   The moment an ambulance clears one intersection (or approaches within 15 seconds), an alert is passed ahead to the next intersection along its path — sharing how urgent the ambulance is and how many seconds of waiting traffic need to clear ahead of it.

---

## 3. Emergency & Ambulance Priority Features

1. **Ambulance Detection & Arrival Countdown:**
   Every incoming road and neighbor connecting link flags whether an ambulance is present and estimates how many seconds remain until it reaches the stop line.

2. **200× Ambulance Priority Weighting:**
   During learning, delaying a single ambulance is penalized **200 times harder** than delaying one regular passenger, and the system earns a steady bonus whenever an ambulance makes forward progress instead of sitting stuck.

3. **Early Emergency Green Switching:**
   Normal traffic waits at least `10 seconds` before changing a green light so cars and buses don't get cut off mid-crossing. When an urgent ambulance needs priority, the signal can switch early after a safe `5-second` minimum floor.

4. **Full-Approach Clearing Option:**
   Because vehicles in mixed Indian traffic may turn right from the left or middle of the road, emergency priority can activate a **whole-side green light** (letting Left, Straight, and Right from that one approach move together) whenever normal partial greens would trap the ambulance behind turning cars.

5. **Multi-Ambulance Fair Scheduling & Cooldown Escape:**
   * When multiple ambulances arrive from different directions at once, they are ranked by urgency and waiting time so no ambulance is starved forever.
   * Multiple ambulances on the same road clear together in one green phase.
   * As soon as an ambulance crosses out of the junction box, priority releases immediately for the next emergency or normal traffic.
   * If an ambulance's approach is genuinely stuck behind jammed traffic for too long (`10+` seconds while green), priority steps back for a short cooldown so cross-traffic can drain the blockage rather than locking the intersection forever.

---

## 4. Indian Traffic Behavior, Signal Rules & Safety Guards

1. **Non-Lane Open-Strip Driving (`10.5 m` Wide Roads):**
   Roads have no rigid lane dividers in the physics engine. Two-wheelers, auto-rickshaws, cars, buses, and ambulances squeeze into open side-to-side gaps anywhere across the `10.5 m` width and can turn Left, Straight, or Right from any lateral position.

2. **Eight Signal Light Options:**
   Every intersection can choose between `4` paired two-way patterns (opposite sides going straight/left together or opposite right turns together) **and** `4` one-side-at-a-time all-direction greens (`North All`, `East All`, `South All`, `West All`) to handle mixed stop-line queues cleanly.

3. **Anti-Starvation & Anti-Flicker Guards:**
   * **Minimum Green Floor (`10 s`):** Keeps lights from flickering rapidly in front of moving buses and platoons.
   * **Anti-Starvation Cap (`60 s`):** Forces a change if any waiting street has been held on red too long (`> 60–90 s`).
   * **Box-Block & Switching Penalties:** Penalizes leaving vehicles stranded inside the middle of the intersection box or changing lights unnecessarily.

4. **Zero Teleporting Cheats:**
   Vehicles never magically disappear or teleport out of traffic jams (`teleports = 0`), keeping all delays and recoveries 100% honest.

5. **Unpredictable Driver & Weather Adaptation:**
   Training includes randomized vehicle speeds, acceleration, gap-squeezing aggressiveness, and vehicle sizes so signal timing stays reliable even when real-world drivers act unpredictably.

6. **Interactive 3D City Viewer, Live Scenarios & Side-by-Side Duel:**
   * Displays live Indian vehicles (two-wheelers, autos, cars, buses, ambulances) moving across their true side-to-side road positions inside a detailed 3D neighborhood.
   * Lets users switch traffic scenarios live (Peak Hour, Light Traffic, Mixed Traffic, Asymmetric Rush, Spillback Stress, and multi-ambulance waves), spawn extra ambulances on demand, focus any junction `J1–J6`, follow any ambulance, inspect live bottleneck stress, and compare two signal systems side-by-side in **Live 3D Duel** with matching traffic spawns.
