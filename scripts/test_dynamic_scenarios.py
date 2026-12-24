import unittest

from env.traffic_env import TrafficEnv


class DynamicSpawnAndCollisionTests(unittest.TestCase):
    def test_deterministic_spawn_batch_identical_across_two_envs(self):
        env_a = TrafficEnv(scenario="amb_multi_junction", seed=0, split="multi_amb", horizon=120)
        env_b = TrafficEnv(scenario="amb_multi_junction", seed=0, split="multi_amb", horizon=120)
        try:
            env_a.reset()
            env_b.reset()
            route_keys = sorted(env_a._route_table.keys())
            batch = [
                {
                    "id": f"dyn_test_{i}",
                    "type": ("two_wheeler", "auto_rickshaw", "car", "bus", "ambulance")[i % 5],
                    "route": list(env_a._route_table[route_keys[i % len(route_keys)]]),
                    "depart_lane": "best",
                    "depart_speed": "desired",
                }
                for i in range(10)
            ]
            env_a.apply_spawn_batch(batch)
            env_b.apply_spawn_batch(batch)
            env_a.step({j: 0 for j in ("J1", "J2", "J3", "J4", "J5", "J6")})
            env_b.step({j: 0 for j in ("J1", "J2", "J3", "J4", "J5", "J6")})
            ids_a = {v["id"]: v["type"] for v in env_a.snapshot()["vehicles"] if v["id"].startswith("dyn_test_")}
            ids_b = {v["id"]: v["type"] for v in env_b.snapshot()["vehicles"] if v["id"].startswith("dyn_test_")}
            self.assertEqual(ids_a, ids_b)
            self.assertGreaterEqual(len(ids_a), 5)
        finally:
            env_a.close()
            env_b.close()

    def test_weather_profile_scales_and_restores_vtype_dynamics(self):
        env = TrafficEnv(scenario="mixed", seed=0, horizon=60)
        try:
            env.reset()
            base_car_spd = env._traci.vehicletype.getMaxSpeed("car")
            base_car_acc = env._traci.vehicletype.getAccel("car")
            env.set_weather_profile(speed_factor=0.65, accel_factor=0.70)
            self.assertAlmostEqual(env._traci.vehicletype.getMaxSpeed("car"), base_car_spd * 0.65, places=3)
            self.assertAlmostEqual(env._traci.vehicletype.getAccel("car"), base_car_acc * 0.70, places=3)
            env.set_weather_profile(speed_factor=1.0, accel_factor=1.0)
            self.assertAlmostEqual(env._traci.vehicletype.getMaxSpeed("car"), base_car_spd, places=3)
            self.assertAlmostEqual(env._traci.vehicletype.getAccel("car"), base_car_acc, places=3)
        finally:
            env.close()

    def test_spillback_burst_has_zero_collisions_and_zero_teleports(self):
        env = TrafficEnv(scenario="spillback_stress", seed=100, split="test", horizon=300)
        try:
            env.reset()
            keys = sorted(env._route_table.keys())
            for step in range(20):
                batch = [
                    {
                        "id": f"sb_{step}_{i}",
                        "type": ("two_wheeler", "auto_rickshaw", "car", "bus")[i % 4],
                        "route": list(env._route_table[keys[(step * 10 + i) % len(keys)]]),
                        "depart_lane": "best",
                        "depart_speed": "desired",
                    }
                    for i in range(10)
                ]
                env.apply_spawn_batch(batch)
                env.step({j: step % 4 for j in ("J1", "J2", "J3", "J4", "J5", "J6")})
            self.assertEqual(env.collision_total, 0)
            self.assertEqual(env.get_metrics()["teleports"], 0)
        finally:
            env.close()

    def test_scenario_director_all_profiles_and_stress_scoring(self):
        from types import SimpleNamespace
        from backend.scenario_director import (
            ALL_LIVE_SCENARIOS,
            ScenarioDirector,
            compute_junction_stress,
        )
        from backend.eval_loader import load_evaluation_payload

        director = ScenarioDirector("peak", seed=7)
        route_table = {
            "W1_E1": ["W_1", "J1_J2", "E_1"],
            "N1_S1": ["N_1", "J1_J4", "S_1"],
            "E2_W2": ["E_2", "J6_J5", "W_2"],
            "S3_N3": ["S_3", "J6_J3", "N_3"],
        }
        for sc in ALL_LIVE_SCENARIOS:
            banner = director.switch(sc, sim_time=50.0)
            self.assertEqual(banner["scenario"], sc)
            spawns, weather, info = director.plan_step(
                sim_time=55.0,
                active_vehicles=100,
                route_table=route_table,
            )
            if sc == "spillback_stress":
                self.assertEqual(len(spawns), 10)
                self.assertEqual(info["active_cap"], 1000)
            elif sc == "rain":
                self.assertLess(weather[0], 0.8)
                self.assertLess(weather[1], 0.8)
            else:
                self.assertGreaterEqual(len(spawns), 1)

        fake_env = SimpleNamespace(
            _junction_approaches={
                "J1": {"W": {"main_edge": "W_1", "pocket_edge": "W_1", "main_len": 200.0, "main_lanes": 3, "pocket_len": 0.0, "pocket_lanes": 0}},
                "J2": {}, "J3": {}, "J4": {}, "J5": {}, "J6": {},
            },
            _junction_out_edges={"J1": {"E": "J1_J2"}, "J2": {}, "J3": {}, "J4": {}, "J5": {}, "J6": {}},
            _last_outgoing_occ={"J1_J2": 0.90},
            _last_vehicles=[SimpleNamespace(edge_id="W_1", speed=0.0, pcu=3.0) for _ in range(12)],
        )
        stress = compute_junction_stress(fake_env)
        self.assertIn("J1", stress)
        self.assertTrue(stress["J1"]["spillback"])
        self.assertGreaterEqual(stress["J1"]["stress_pct"], 62.0)

        eval_payload = load_evaluation_payload()
        self.assertEqual(eval_payload["default_suite_id"], "held_out_baseline")
        held = eval_payload["suites"][0]
        self.assertEqual(len(held["rows"]), 7)
        self.assertAlmostEqual(held["rows"][0]["pax_wait"], 93.44, places=2)
        self.assertAlmostEqual(held["rows"][6]["amb_delay"], 10.93, places=2)
