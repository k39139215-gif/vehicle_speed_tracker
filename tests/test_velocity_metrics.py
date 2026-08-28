import unittest
import math

class TestVelocityCalculation(unittest.TestCase):
    def calculate_speed_kmh(self, p1, p2, dt_seconds):
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        dist_meters = math.sqrt(dx**2 + dy**2)
        speed_mps = dist_meters / dt_seconds
        return speed_mps * 3.6

    def test_city_speed_limit(self):
        # 50 km/h = ~13.88 m/s -> over 0.2s moves 2.77 meters
        speed = self.calculate_speed_kmh((0.0, 0.0), (0.0, 2.777), dt_seconds=0.2)
        self.assertAlmostEqual(speed, 50.0, places=1)

    def test_highway_speed(self):
        speed = self.calculate_speed_kmh((10.0, 5.0), (10.0, 7.777), dt_seconds=0.1)
        self.assertAlmostEqual(speed, 100.0, places=1)

    def test_stationary_vehicle(self):
        speed = self.calculate_speed_kmh((5.0, 5.0), (5.0, 5.0), dt_seconds=0.1)
        self.assertEqual(speed, 0.0)

if __name__ == '__main__':
    unittest.main()
