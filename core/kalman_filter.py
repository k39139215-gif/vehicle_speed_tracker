class VelocityKalmanFilter:
    """1D Kalman filter to eliminate bounding-box centroid jitter from velocity readings."""
    def __init__(self, process_noise=0.05, measurement_noise=0.8):
        self.q = process_noise
        self.r = measurement_noise
        self.x = 0.0
        self.p = 1.0
        self.initialized = False

    def update(self, measurement):
        if not self.initialized:
            self.x = measurement
            self.initialized = True
            return self.x
            
        p_pred = self.p + self.q
        k = p_pred / (p_pred + self.r)
        self.x = self.x + k * (measurement - self.x)
        self.p = (1 - k) * p_pred
        return self.x

if __name__ == "__main__":
    kf = VelocityKalmanFilter()
    raw = [60.2, 59.8, 64.1, 60.0, 58.9, 61.2]
    smoothed = [round(kf.update(s), 2) for s in raw]
    print("Smoothed:", smoothed)
