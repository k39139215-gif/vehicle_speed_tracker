# Homography & Perspective Transformation Architecture

## Overview
Vehicle speed tracking converts 2D camera pixel coordinates into real-world 3D metric coordinates through a 4-point homography projection matrix H.

### Calibration Steps
1. **Selection of Source Polygon**: Identify 4 reference points on the road plane (e.g. standard lane markings, typically 3.0m wide by 15.0m long).
2. **Target Rectification Plane**: Map to an overhead orthogonal bird's-eye canvas where coordinates correspond strictly to meters.
3. **Temporal Velocity Calculation**:
   v = (distance in meters / dt_seconds) * 3.6 km/h
