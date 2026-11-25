"""Sun/Earth pointing model (reference)."""
import numpy as np
from .config import MU_EARTH, R_EARTH, ORBIT_PERIGEE_R_M

def sun_direction(t, year=365.25*86400.0, phase0=0.5*np.pi):
    ang=2*np.pi*t/year + phase0
    return np.array([np.cos(ang), np.sin(ang), 0.0])

def earth_direction(t, altitude=ORBIT_PERIGEE_R_M, phase0=0.0):
    r = altitude
    n = float(np.sqrt(MU_EARTH / r**3))
    ang = n*t + phase0
    pos = np.array([r*np.cos(ang), r*np.sin(ang), 0.0])
    return -pos / np.linalg.norm(pos)  # nadir (toward Earth)

def earth_target_direction(t, lon_deg=0.0, lat_deg=0.0, altitude=0.0):
    # ECI position of a ground point at given lon/lat, plus Earth rotation.
    lon = np.deg2rad(lon_deg); lat = np.deg2rad(lat_deg)
    # Earth rotation angle (simplified): theta = omega_earth * t
    omega_e = 7.2921159e-5  # rad/s
    theta = omega_e * t
    # position in ECEF
    r_e = R_EARTH + altitude
    x = r_e * np.cos(lat) * np.cos(lon)
    y = r_e * np.cos(lat) * np.sin(lon)
    z = r_e * np.sin(lat)
    p_ecef = np.array([x, y, z])
    # rotate ECEF -> ECI by theta about Z
    R = np.array([[np.cos(theta), -np.sin(theta), 0],
                  [np.sin(theta),  np.cos(theta), 0],
                  [0, 0, 1]])
    p_eci = R @ p_ecef
    # spacecraft position (elliptical orbit at perigee)
    r = ORBIT_PERIGEE_R_M
    n = float(np.sqrt(MU_EARTH / r**3))
    ang = n * t
    sc = np.array([r*np.cos(ang), r*np.sin(ang), 0.0])
    d = p_eci - sc
    return d / np.linalg.norm(d)

def earth_pointing_quaternion(earth_dir_n, roll_ref=None, zenith=False):
    target = -np.asarray(earth_dir_n, dtype=float) if zenith else np.asarray(earth_dir_n, dtype=float)
    target = target / np.linalg.norm(target)
    if roll_ref is None:
        roll_ref = np.array([0.0, 1.0, 0.0])
    x = target
    r = np.asarray(roll_ref, dtype=float) - (np.asarray(roll_ref, dtype=float) @ x) * x
    if np.linalg.norm(r) < 1e-9:
        r = np.array([0, 0, 1]) - (np.array([0, 0, 1]) @ x) * x
    if np.linalg.norm(r) < 1e-9:
        r = np.array([0, 1, 0])
    r = r / np.linalg.norm(r)
    z = np.cross(x, r); z = z / np.linalg.norm(z)
    y = np.cross(z, x); y = y / np.linalg.norm(y)
    R = np.array([x, y, z])
    from .dynamics import dcm_to_quat
    return dcm_to_quat(R)

def sun_pointing_quaternion(sun_dir_n, roll_ref=None):
    if roll_ref is None: roll_ref=np.array([1.0,0,0])
    x=sun_dir_n/np.linalg.norm(sun_dir_n)
    r=roll_ref - (roll_ref@x)*x
    if np.linalg.norm(r)<1e-9:
        r=np.array([0,0,1]) - (np.array([0,0,1])@x)*x
    if np.linalg.norm(r)<1e-9:
        r=np.array([0,1,0])
    r=r/np.linalg.norm(r)
    z=np.cross(x,r); z=z/np.linalg.norm(z)
    y=np.cross(z,x); y=y/np.linalg.norm(y)
    R=np.array([x,y,z])
    # dcm_to_quat
    from .dynamics import dcm_to_quat
    return dcm_to_quat(R)
