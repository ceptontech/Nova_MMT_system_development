# %%
import numpy as np
from scipy.interpolate import interp2d
import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.ticker as ticker
rc('font',**{'family':'sans-serif','sans-serif':['Arial']})
plt.rcParams.update({'font.size': 14})
import time
import tensorflow as tf
import scipy.optimize as opt
import seaborn as sns

from scipy.integrate import quad
# from front_window_Fresnel_loss import ws_main
# INPUTS

# Design parameters
FOV_min = -60 # [deg]
FOV_max = 60 # [deg]
pivot_distance_from_edge = 15 # [mm] 35
galvo_pivot_arm = 8 # [mm]

# OM parameters
TX_eff = 1 
RX_width = 8 # [mm]
TX_width = 8 # [mm] ############################## CHANGE FOR EACH MAXEMIL OPTION
TX_RX_gap = -8 # [mm]
optics_TTL = 60 # [mm]
lens_housing_tx_thickness = 1.0 # [mm] TX side lens housing thickness
lens_housing_rx_thickness = 1.0 # [mm] TX side lens housing thickness

# Optimization parameters
weights = np.array([1, 0, .4, 0.0]) # [RI, depth, width, RI symmetry]
# (laser_angle, Galvo_mirror_width, TX_left_offset_x, TX_left_offset_y)
param_bounds = ((-3, 3), (15, 35), (-10, 15), (-50, -20)) 
param_initial_guess = (-1, 33, 0, -38) # (laser_angle, Galvo_mirror_width, TX_left_offset_x, TX_left_offset_y)

# Beam properties
beam_width_variation = 0.2 # [1] Scale for Apex sensors
source_size = 250 # [microns]
spad_size = 10 # [microns]
f_rx = 7.5 # [mm] RX focal length
tx_comp_ratio = 1.0 # TX compression ratio 
poc_tx_factor = 0.45 # Approximate ratio of POC to model 
n_spad_poc = 3
f_baseline = 40 # from ultra POC


# Mechanical/electrical 
lens_height = 14.5 # [mm]

board_space_behind_focus = 13.5 # [mm] TX and RX electronics to added to optical TTL
N_wall_thickness = 1.5 # [mm] External wall thicknesses
S_wall_thickness = 1.0 # [mm] External wall thicknesses
E_wall_thickness = 1.0 # [mm] External wall thicknesses
W_wall_thickness = 1.5 # [mm] External wall thicknesses

# FUNCTION DEFS

# Lens vertical RI loss function
def lens_vRI_func(theta_v):
    # vRI = np.interp(np.abs(theta_v), (0, 10), (1., 0.9), right=0.9) # Linear function
    rolloff_percentage = 90 # [%]
    rolloff_angle = 12 * (35/7.5) # [deg] 12deg is from Logan's estimate base off Ultra 35mm EFL
    vRI = np.exp(np.log(rolloff_percentage / 100) * theta_v**2 / rolloff_angle**2) # Gaussian roll-off
    return vRI

class optical_surface:
    def __init__(self, name, center_point, surface_norm):
        self.name = name
        self.center_point = center_point
        self.surface_norm = surface_norm
class line_object:
    def __init__(self, name, line_point, line_vector):
        self.name = name
        self.line_point = line_point
        self.line_vector = line_vector
               
def reflection(v_in, surface_n):
    # print(v_in)
    # print(surface_n)
    # v_in: incident cevtor
    # surface vector: the normal of reflection surface
    if len(np.shape(surface_n)) > 1: # 2 dimension
        # np.dot(v_in.reshape(1, 3), surface_n)[0]
        return np.tile(v_in, (np.shape(surface_n)[-1],1)) - \
            2*np.dot(v_in.reshape(1, 3), surface_n)[0].reshape((np.shape(surface_n)[-1],1))\
                *surface_n.transpose()
    else:
        return v_in-2*np.dot(v_in, surface_n)*surface_n
    
def tand(angle):
    return np.tan(np.deg2rad(angle))

def gaussian_func(x, w):
    A = np.sqrt(2) / (np.sqrt(np.pi) * w)
    return A * np.exp(-2 * (x/w)**2)

def integrate_gaussian(w, x0, x1):
    integral, _ = quad(gaussian_func, x0, x1, args=(w))
    return integral

# Function to calculate vertical RI -- assuming top hat beam
def calc_vert_loss_rect(dz, h_mirror, h_lens):
    if (dz > 0.5*(h_mirror + h_lens)) or (dz < -0.5*(h_mirror + h_lens)):
        return 1
    else:
        upper_bnd = np.min([dz+ h_lens/2, h_mirror/2])
        lower_bnd = np.max([dz- h_lens/2, -h_mirror/2])
        return 1 - (upper_bnd - lower_bnd) / h_lens
    # if h_lens > h_mirror:
    #     h_lens = h_mirror
    # # dz = np.abs(dz)
    # # If whole beam is inside mirror, return 1.0
    # if np.abs(dz-(h_mirror - h_lens) / 2) :
    #     return 0.0
    # # Otherwise, use a linear scaling
    # dz_adj = dz - (h_mirror - h_lens) / 2
    # return np.min((dz_adj / h_lens, 1.0))


# Function to calculate vertical RI -- assuming Gaussian beam profile
def calc_vert_loss_gauss(dz, h_mirror, d_tx):
    # Compute integral between displaced mirror edges
    w0 = 1.85 #7 * (f_rx/f_baseline) Estimated from Nova 1050 Zemax NSC simulation result 30mm away from 1st lens
    zr = np.pi* w0**2 / 940e-6 
    theta0 = 940e-6/np.pi/w0
    theta_meas = np.deg2rad(0.15)
    M_sqr = theta_meas/theta0
    w_esq_guassian = w0 * np.sqrt(1+ M_sqr**2 * (d_tx/zr)**2) # [mm] vertical 1/e^2 half width of TX beam

    refl_energy = integrate_gaussian(w_esq_guassian, -h_mirror / 2 + dz, h_mirror / 2 + dz)
    return 1 - refl_energy

def calc_vert_loss(theta_z, L, h_mirror, h_lens):
    return calc_vert_loss_gauss(theta_z, L, h_mirror, h_lens)

# Tools for multiple magnosteer positon results
# Gaussian smoothing
def gaussian_smoothing(input_map, vfov, scale_deg, scale):
    output_map_rows = []
    for input_row, v_ang in zip(input_map, vfov):
        if np.abs(v_ang) >= scale_deg:
            output_map_rows.append(input_row)
            continue
        g_scale = np.exp(np.log(scale) * v_ang**2 / scale_deg**2) # Gaussian roll-off
        output_map_rows.append(g_scale * input_row)
    return np.row_stack(output_map_rows)

def shift_and_fill(arr, N):
    if N > 0:  # Positive shift (upwards)
        shifted = arr[N:]
        zeros = np.zeros((N, arr.shape[1]))
        result = np.vstack((shifted, zeros))
    elif N < 0:  # Negative shift (downwards)
        shifted = arr[:N]
        zeros = np.zeros((-N, arr.shape[1]))
        result = np.vstack((zeros, shifted))
    else:  # No shift
        result = arr

    return result
    
def rotate_vector(v, theta):

    # Define the rotation matrix for a rotation about the z-axis
    R_z = np.array([
        [np.cos(np.deg2rad(theta)), -np.sin(np.deg2rad(theta)), 0],
        [np.sin(np.deg2rad(theta)), np.cos(np.deg2rad(theta)), 0],
        [0, 0, 1]
    ])

    # Rotate the vector
    rotated_v = np.dot(R_z, v)
    
    return rotated_v

def draw_surface(ax, p1, p2, p3, p4):
    x1=np.array([[p1[0], p2[0]], [p3[0], p4[0]]])
    y1=np.array([[p1[1], p2[1]], [p3[1], p4[1]]])
    z1=np.array([[p1[2], p2[2]], [p3[2], p4[2]]])
    ax.plot_surface(x1, y1, z1, color = 'k', linewidth = 5, antialiased=False)

def line_plane_intersect(line_object, plane_object):
    # This function returns the intersect point of a line and a plane
    # Plane is defined as plane_point and its norm n
    # Line is defined as point_line and its direction v_line.
    # n: normal vector of the Plane 
    # plane_point: any point that belongs to the Plane 
    # point_line: point on the line   
    # v_line: directional vector of the line
    # plane function: vp1*(x-n1)+vp3*(y-n2)+vp3*(z-n3)
    # line function: x = m1 + v1 * t, y = m2 + v2*t, z = m3 + v3*t
    # t = ((n1 – m1)*vp1+(n2 – m2)*vp2+(n3 – m3)*vp3) / (vp1* v1+ vp2* v2+ vp3* v3)
    plane_point = plane_object.center_point
    point_line = line_object.line_point
    v_line = line_object.line_vector
    n = plane_object.surface_norm
    w = plane_point - point_line
    if np.shape(n)[-1] > 3:
        n = n.transpose()
        t = np.dot(n, w) / np.dot(n, v_line)
        # temp = t.reshape((len(t), 1)) * v_line.reshape((1,len(v_line)))
        return np.tile(point_line, (len(t),1)) + \
            t.reshape((len(t), 1)) * v_line.reshape((1,len(v_line)))
    else:
        t = np.dot(n, w) / np.dot(n, v_line)
        return point_line + t * v_line

def optics_plane_def_func(plane_center_point, norm_vector, width, ax, plot_flag):
    # Please be sure to check the signs for norm_vector that feeds into this function
    # get vector's angle to x, y, z axis
    # angle = np.arccos(norm_vector.transpose()/np.linalg.norm(norm_vector.transpose()))
    norm_vector = norm_vector / np.linalg.norm(norm_vector)
    width_vector = np.array([-norm_vector[1], norm_vector[0], 0])

    # print(f'angle = {np.rad2deg(angle)}')
    plane_half_height = 100
    M1 = np.array([plane_center_point[0] + width/2*width_vector[0], \
                   plane_center_point[1] + width/2*width_vector[1], \
                   plane_center_point[2] + plane_half_height])
    M2 = M1 + np.array([0, 0, M1[-1] - 2*plane_half_height])
    M3 = np.array([plane_center_point[0] - width/2*width_vector[0], \
                   plane_center_point[1] - width/2*width_vector[1], \
                   plane_center_point[2] - plane_half_height])
    M4 = M3 + np.array([0, 0, M3[-1] + 2*plane_half_height])
    if plot_flag:
        draw_surface(ax, M1, M2, M3, M4)
    return M1, M3

def calculate_beam_path_binocular(line_object1, optical_surface1, \
                                  ax, Tx_flag, plot_flag):
    # print(line_object.line_point)
    if Tx_flag:
        colors = 'blue' # Tx
    else:
        colors = 'red' # Rx

    P_laser = line_object1.line_point
    # P_mirror = line_plane_intersect(optical_surface1.surface_norm, optical_surface1.center_point\
    #                             , line_object.line_point, line_object.line_vector)
    P_galvo = line_plane_intersect(line_object1, optical_surface1)
    v_laser = P_galvo - P_laser
    
    # Galvo_mirror_norm = optical_surface2.surface_norm
    v_galvo_out = reflection(v_laser, optical_surface1.surface_norm)
    
    if plot_flag:
        ax.quiver(*P_laser, *v_laser, color=colors)
        ax.quiver(*P_galvo, *v_galvo_out,color=colors)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel('z')
        ax.set(xlabel='x', ylabel='y', zlabel='z')
        # fig.tight_layout()
        ax.view_init(azim = -90, elev = 90)
        ax.axis('equal')
        # ax.set_title('Mirror at a fix location')

    line_galvo_out = line_object(name = 'galvo_out', \
                                line_point = P_galvo, line_vector = v_galvo_out)
    return line_galvo_out

def RI_func(line1, line2, plane_object, plane_width, reflection_flag):
    P1 = line_plane_intersect(line1, plane_object)
    P2 = line_plane_intersect(line2, plane_object)
    M1, M2 = optics_plane_def_func(plane_object.center_point, \
                                   plane_object.surface_norm, plane_width, None, 0)
    # 
    matrix_flag = False
    ### 1st find out the max and min ends of the line object and plane object
    if len(np.shape(P1)) > 1: # matrized
        P1_x = P1[0][0]
        P2_x = P2[0][0]
        M1_x = M1[0][0]
        M2_x = M2[0][0]
        matrix_flag = True
        M1[-1] = np.zeros(len(M1[0]))
        M2[-1] = np.zeros(len(M2[0]))
    else:
        P1_x = P1[0]
        P2_x = P2[0]
        M1_x = M1[0]
        M2_x = M2[0]
        M1[-1] = 0
        M2[-1] = 0

    if P1_x < P2_x:
        P_min1 = P1
        P_max1 = P2
    else:
        P_min1 = P2
        P_max1 = P1
    if M1_x < M2_x:
        P_min2 = M1
        P_max2 = M2
    else:
        P_min2 = M2
        P_max2 = M1

    len1 = np.linalg.norm(P2-P1, axis = -1)
    len2 = np.linalg.norm(M2-M1, axis = -1)
    # print(f'M2 = {M2}')
    # print(f'M1 = {M1}')
    
    if matrix_flag:
        P_min1_x = P_min1[0][0]
        P_min2_x = P_min2[0][0]
        P_max1_x = P_max1[0][0]
        P_max2_x = P_max2[0][0]
    else:
        P_min1_x = P_min1[0]
        P_min2_x = P_min2[0]
        P_max1_x = P_max1[0]
        P_max2_x = P_max2[0]

    # find left most point
    if P_min1_x > P_min2_x:
        P_min = P_min2
        len_right = len1
        len_left = len2
    else:
        P_min = P_min1
        len_right = len2
        len_left = len1
    
    # find right most point
    if P_max1_x > P_max2_x:
        P_max = P_max1
    else:
        P_max = P_max2

    overlap = np.linalg.norm(P_max - P_min) - len1 - len2 # if negative value then there is overlap, positive value means a gap
    # print(overlap)
    # print(f'len1 = {len1}')
    # print(f'len2 = {len2}')
    overlap_flag = (overlap <= 0)
    if len_right == len1:
        transmission = len_right - abs(overlap)*overlap_flag
    else:
        transmission = len_left - abs(overlap)*overlap_flag
    
    if reflection_flag:
        return abs(overlap)*overlap_flag / len1
    else:
        return transmission / len1


def main_calculation_func(params = [0, 55, -1, -60], FOV = np.arange(-50, 51, 2.3),\
                          opt_flag = False, plot_flag = False, report_points=False):
     
    ax = None
    # Rx_width = 24.75 # [mm]
    # Tx_width = 15 - 0.25 # [mm]
    # Tx_Rx_gap = .5 # [mm]
    Rx_width = RX_width
    Tx_width = TX_width
    Tx_Rx_gap = TX_RX_gap

    # optics_TTL = 45 # [mm]
    total_TTL = optics_TTL + board_space_behind_focus

    galvo_pivot_distance = galvo_pivot_arm

    # pivot_distance_from_edge = 35

    laser_angle = params[0]
    Galvo_mirror_width = params[1]
    OM_offset_x = params[2]
    OM_offset_y = params[3]
    
    RI = np.zeros(len(FOV))
    RX_RI = RI.copy()
    d2galvo_rx = RI.copy()
    d2galvo_tx = RI.copy()
    # plot_flag = False

    galvo_max_y = 0.
    galvo_max_x = 0.
    galvo_min_x = 0.

    # Define OM objects
    v_laser = np.array([np.sin(np.deg2rad(laser_angle)), np.cos(np.deg2rad(laser_angle)), 0])
    P0 = np.array([OM_offset_x, OM_offset_y, 0])
    P_rx = np.row_stack((
        P0, 
        P0 + rotate_vector(v_laser, -90) * Rx_width / 2,
        P0 + rotate_vector(v_laser, -90) * Rx_width
    ))
    P_laser = np.row_stack((
        P0 + rotate_vector(v_laser, -90) * (Rx_width + Tx_Rx_gap),
        P0 + rotate_vector(v_laser, -90) * (Rx_width + Tx_Rx_gap + Tx_width / 2),
        P0 + rotate_vector(v_laser, -90) * (Rx_width + Tx_Rx_gap + Tx_width),
    ))
    v_rx = np.copy(v_laser)

    # Make OM surface for clipping detection
    OM_center_pt = (P_rx[0] + P_laser[-1]) / 2
    OM_width = np.sqrt((P_rx[0][0] - P_laser[-1][0])**2 + (P_rx[0][1] - P_laser[-1][1])**2) + 2 # Add 1mm to each side for structure
    OM_surface = optical_surface("OM", OM_center_pt, v_laser)

    if report_points:
        print('\nReporting points for design with:')
        print(f'Laser angle = {params[0]:.2f}°')
        print(f'Galvo width = {params[1]:.2f} mm')
        print(f'OM left point x offset = {params[2]:.2f} mm')
        print(f'OM left point y offset = {params[3]:.2f} mm')
        print(f'Pivot point distance to mirror surface = {galvo_pivot_distance} mm')
        print(f'RX width = {Rx_width:.2f} mm')
        print(f'TX width = {Tx_width:.2f} mm')
        print(f'TX-RX gap = {Tx_Rx_gap:.2f} mm')

        d_label = 2
        fig2 = plt.figure(figsize=(3.5,3), dpi=300)
        ax2 = fig2.add_subplot(111)
        ax2.scatter([0], [0], s=20, color='red', marker='o', edgecolors='black', linewidth=0.75, zorder=4)
        ax2.text(-d_label, d_label, '(0,0)', ha='right', va='bottom', fontsize=8, color='black', zorder=5)
        ax2.axis('equal')
        ax2.grid(visible=True, which='major', color='#DDDDDD', zorder=1)
        ax2.minorticks_on()
        ax2.grid(visible=True, which='minor', color='#DDDDDD', linewidth=0.5, zorder=1)
        ax2.set_xlabel('x [mm]')
        ax2.set_ylabel('y [mm]')
        if pivot_distance_from_edge <=0:
            pivot_edge_label = 'centered'
        else:
            pivot_edge_label = f'{pivot_distance_from_edge}mm from edge'
        ax2.set_title(f'MagnoSteer width = {params[1]:.2f}mm; pivot arm = {galvo_pivot_distance}mm; pivot {pivot_edge_label}', fontsize=8)

    TX_RI_min = 1
    for k in range(len(FOV)):
        if plot_flag:
            fig = plt.figure(figsize=(6,6), dpi = 100)
            ax = fig.add_subplot(111, projection='3d') 
        
        # MMT_mirror_s = optical_surface("MMT_mirror_s", MMT_mirror_center_point_s, MMT_mirror_norm_s)
        # Galvo mirror surface
        Galvo_mirror_offset_x = 0
        Galvo_mirror_offset_y = 0
        
        # Galvo_mirror_angle = 70
        Galvo_mirror_angle = (90 - FOV[k] - laser_angle) / 2
        Galvo_mirror_center_point = np.array([Galvo_mirror_offset_x, Galvo_mirror_offset_y, 0])
        Galvo_mirror_norm = np.array([np.sin(np.deg2rad(Galvo_mirror_angle)),\
                                    -np.cos(np.deg2rad(Galvo_mirror_angle)), \
                                        0*np.cos(Galvo_mirror_angle)])
        
        # Project pivot distance along norm to get galvo mirror center point
        if pivot_distance_from_edge <= 0:
            d_pivot = np.array([0, 0, 0])
        else:
            pivot_dist_to_mirror_center = Galvo_mirror_width / 2 - pivot_distance_from_edge
            to_center_norm = rotate_vector(Galvo_mirror_norm, -90)
            d_pivot = pivot_dist_to_mirror_center * to_center_norm
        Galvo_mirror_center_point = Galvo_mirror_center_point + galvo_pivot_distance * Galvo_mirror_norm + d_pivot

        M_galvo_1, M_galvo_3 = optics_plane_def_func(Galvo_mirror_center_point, \
                                        Galvo_mirror_norm,
                                        Galvo_mirror_width, ax, plot_flag)
        Galvo_mirror = optical_surface("galvo_mirror", Galvo_mirror_center_point, Galvo_mirror_norm)

        # Plot OM surface 
        _, _ = optics_plane_def_func(OM_center_pt, v_laser, OM_width, ax, plot_flag)

        if np.max((M_galvo_1[1], M_galvo_3[1])) > galvo_max_y:
            galvo_max_y = np.max((M_galvo_1[1], M_galvo_3[1]))
        if np.max((M_galvo_1[0], M_galvo_3[0])) > galvo_max_x:
            galvo_max_x = np.max((M_galvo_1[0], M_galvo_3[0]))
        if np.min((M_galvo_1[0], M_galvo_3[0])) < galvo_min_x:
            galvo_min_x = np.min((M_galvo_1[0], M_galvo_3[0]))

        # Find distances from middle of TX/RX to galvo

        # TX
        tx_line = line_object(name = 'laser_in', line_point = P_laser[1,:], line_vector = v_laser)
        p_tx_galvo = line_plane_intersect(tx_line, Galvo_mirror)
        d2galvo_tx[k] = np.linalg.norm(p_tx_galvo - P_laser[1,:])

        # RX
        rx_line = line_object(name = 'Rx', line_point = P_rx[1,:], line_vector = v_rx)
        p_rx_galvo = line_plane_intersect(rx_line, Galvo_mirror)
        d2galvo_rx[k] = np.linalg.norm(p_rx_galvo - P_rx[1,:])

        ########### calculate beam path

        line_Tx_in, line_Tx_out, line_Rx_in, line_Rx_out = [], [], [], []
        for i in range(len(P_laser)):
            laser_in = line_object(name = 'laser_in', line_point = P_laser[i,:], line_vector = v_laser)
            line_Tx_in.append(laser_in)

            Rx_in = line_object(name = 'Rx', line_point = P_rx[i,:], line_vector = v_rx)
            line_Rx_in.append(Rx_in)

            line_out_tx = calculate_beam_path_binocular(laser_in, Galvo_mirror, ax, True, plot_flag)
            line_Tx_out.append(line_out_tx)

            line_out_rx = calculate_beam_path_binocular(Rx_in, Galvo_mirror, ax, False, plot_flag)
            line_Rx_out.append(line_out_rx)

            # # Check if beam is outside galvo mirror, if so, use galvo mirror edge to define output beam
            # P1 = line_plane_intersect(line1, Galvo_mirror)
            # # print(P1)
            # if P1[0] > M_galvo_1[0]:
            #     line3 = line_object(name = 'line3', line_point = [M_galvo_1[0],M_galvo_1[1],0],\
            #                          line_vector = line2.line_vector)
            #     line_Tx_out[-1] = line3
            #     # print(line3.line_point)


        Tx_trans_surface1 = RI_func(line_Tx_in[0], line_Tx_in[-1], Galvo_mirror, Galvo_mirror_width, True)
        Tx_trans_surface2 = RI_func(line_Tx_out[0], line_Tx_out[-1], OM_surface, OM_width, False)
        
        Rx_trans_surface1 = RI_func(line_Rx_out[0], line_Rx_out[-1], OM_surface, OM_width, False)
        Rx_trans_surface2 = RI_func(line_Rx_in[0], line_Rx_in[-1], Galvo_mirror, Galvo_mirror_width, True)

        RI[k] = Tx_trans_surface1 * Tx_trans_surface2 * \
              Rx_trans_surface1 * Rx_trans_surface2
        RX_RI[k] = Rx_trans_surface1 * Rx_trans_surface2
        
        if (Tx_trans_surface1 * Tx_trans_surface2) < TX_RI_min:
            TX_RI_min = (Tx_trans_surface1 * Tx_trans_surface2)
        
        if report_points:
            print(f'\nPoints for FOV = {FOV[k]}deg (all dim. in mm, deg):')
            print('Pivot = (0, 0)')
            print(f'Galvo angle = {Galvo_mirror_angle:.2f}°')
            print(f'Galvo mid pt = ({Galvo_mirror_center_point[0]:.2f}, {Galvo_mirror_center_point[1]:.2f})')
            print(f'Galvo edge0 = ({M_galvo_1[0]:.2f}, {M_galvo_1[1]:.2f})')
            print(f'Galvo edge1 = ({M_galvo_3[0]:.2f}, {M_galvo_3[1]:.2f})')

            ax2.plot((M_galvo_1[0], M_galvo_3[0]), (M_galvo_1[1], M_galvo_3[1]), '-', linewidth=1.5, c='#333333', alpha=0.7, zorder=4)
            ax2.scatter((M_galvo_1[0], M_galvo_3[0]), (M_galvo_1[1], M_galvo_3[1]), marker='o', c='#333333', alpha=0.7, linewidth=0, zorder=4)
            ax2.text(M_galvo_1[0]+2*d_label, M_galvo_1[1]-0, f'{Galvo_mirror_angle:.2f}° (FOV={float(FOV[k]):.1f}°)', ha='left', va='center', fontsize=4, color='black', zorder=5)


    # Find intersection between RX reflection and TX left edge
    p_OM_back_left = P0 - total_TTL * v_laser
    p_OM_back_right = P_laser[-1] - total_TTL * v_laser

    p_OM_hsg_front_left = P0 + lens_housing_rx_thickness * rotate_vector(v_laser, 90)
    p_OM_hsg_front_right = P_laser[-1] + lens_housing_rx_thickness * rotate_vector(v_laser, -90)

    p_OM_hsg_back_left = p_OM_back_left + lens_housing_rx_thickness * rotate_vector(v_laser, 90)
    p_OM_hsg_back_rigth = p_OM_back_right + lens_housing_rx_thickness * rotate_vector(v_laser, -90)

    max_width = galvo_max_y - np.min((p_OM_hsg_back_left[1], p_OM_hsg_back_rigth[1])) + N_wall_thickness + S_wall_thickness

    max_depth = np.max((galvo_max_x, p_OM_hsg_front_right[0], p_OM_hsg_back_rigth[0])) - np.min((galvo_min_x, p_OM_hsg_front_left[0], p_OM_hsg_back_left[0])) + E_wall_thickness + W_wall_thickness
    # print(max_depth)
    # if plot_flag:
    #     ax.scatter(p_fold[0], p_fold[1], 0.5, c='red', s=30, marker='o')

    if report_points:
        TX0 = P_laser[0]
        TX1 = P_laser[-1] 
        RX0 = P_rx[0] 
        RX1 = P_rx[-1] 
        print(f'\nStatic components (all dim. in mm, deg):')
        print(f'TX edge0 = ({TX0[0]:.2f}, {TX0[1]:.2f})')
        print(f'TX edge1 = ({TX1[0]:.2f}, {TX1[1]:.2f})')
        print(f'RX edge0 = ({RX0[0]:.2f}, {RX0[1]:.2f})')
        print(f'RX edge1 = ({RX1[0]:.2f}, {RX1[1]:.2f}) \n')

        TX_color = 'C0'
        ax2.plot((TX0[0], TX1[0]), (TX0[1], TX1[1]), '-', linewidth=1.5, c=TX_color, alpha=1, zorder=4)
        ax2.scatter((TX0[0], TX1[0]), (TX0[1], TX1[1]), marker='o', c=TX_color , alpha=1, linewidth=0, zorder=4)
        ax2.text(TX1[0]+2*d_label, TX1[1]+d_label, f'({TX1[0]:.2f}, {TX1[1]:.2f})', ha='left', va='center', fontsize=8, color='black', zorder=5)

        RX_color = 'C3'
        ax2.plot((RX0[0], RX1[0]), (RX0[1], RX1[1]), '-', linewidth=1.5, c=RX_color, alpha=1, zorder=4)
        ax2.scatter((RX0[0], RX1[0]), (RX0[1], RX1[1]), marker='o', c=RX_color , alpha=1, linewidth=0, zorder=4)
        ax2.text(RX0[0]-2*d_label, RX0[1]+d_label, f'({RX0[0]:.2f}, {RX0[1]:.2f})', ha='right', va='bottom', fontsize=8, color='black', zorder=5)

        ax2.text(TX0[0]-2.5*d_label, TX0[1]+1.5*d_label, f'tilt = {-params[0]:.2f}°', ha='center', va='bottom', fontsize=8, color='black', zorder=5)

    # weights = np.array([0.80, 1, 1, 1]) # [RI, depth, width, RI symmetry]
    # Fix RI nan values
    RI[np.isnan(RI)] = 0

    # Compute RI contribution
    RI_norm = len(RI)**2 # [n^2]
    RI_contribution = RI_norm - np.sum(RI) * len(RI[RI>=0.95]) #- 0 * RI_norm * (TX_RI_min < 0.5)

    # Compute RI symmetry criterion
    RI_sym = 0
    for i in range(int(np.floor(len(RI) / 2))):
        RI_sym += (RI[i] - RI[-(i+1)])**2


    # Combine to compute cost function
    max_depth_norm = 90 # [mm] -- subject to change with package size
    max_width_norm = 120 # [mm] -- subject to change with package size
    cost_func = weights[0] * RI_contribution / RI_norm + \
        weights[1] * max_depth / max_depth_norm + \
        weights[2] * (max_width / max_width_norm) + \
        weights[3] * RI_sym * 2 
    #  # weights[2] * max_width / max_width_norm + \
    
    if opt_flag:
        # if np.any(RI < 0.001): return 100000
        # if cost_func < 0: return np.exp(-cost_func)
        return cost_func
    else:
        return RI, max_depth, max_width, RX_RI, (d2galvo_tx, d2galvo_rx)

if __name__ == '__main__':
    ############################################################################################################
    ### For parameter sweep
    t_start = time.time()
    # [laser_angle, Galvo_mirror_width, Tx_center_offset_x, Tx_center_offset_y]
    # params = np.array([-5, 75, 17, -60])
    # FOV_min = -60
    # FOV_max = 60
    FOV = np.arange(FOV_min, FOV_max+1, 1.0)
    # _, _, _ = main_calculation_func(params, [-50, 0, 50], 0, 1) # call just for plotting
    # RI, max_depth, max_width = main_calculation_func(params, FOV, 0, 0) # call again for full FOV calculation
    ################## Optimization
    ### Scipy approach
    # params_guess = (-8, 105, -15, -150)
    # bnds = ((-15, 15), (70, 135), (-70, 0), (-150, -60))

    # Use quadratic programming
    # result = opt.minimize(main_calculation_func, param_initial_guess, (FOV, True, False),\
    #                       method = 'trust-constr', bounds = param_bounds, options={'disp': True, 'maxiter': 2000})
    
    # #Use genetic algorithm
    result = opt.differential_evolution(main_calculation_func, bounds=param_bounds, x0=param_initial_guess, args=(FOV, True, False),
                                        strategy='best1bin', workers=8, disp=True, polish=True, maxiter=70,
                                        popsize=30)
    
    opt_parameters = result.x

    print(result)

    _ = main_calculation_func(opt_parameters, [FOV_min, 0, FOV_max], 0, 1, report_points=True) # call once just for plotting 3 FOVs
    RI, max_depth, max_width, RX_RI, galvo_dists = main_calculation_func(opt_parameters, FOV, 0, 0) # call again for full FOV calculation
    print(result)
    t_end = time.time()
    print(f'Time elapsed = {t_end - t_start}')

    # Calculate scaling for distance sense
    # Scale beam variation from Apex
    scaled_beam_variation = beam_width_variation * 20 / (f_rx * tx_comp_ratio)
    # Find the number of spads required
    beam_size = source_size * (1 + scaled_beam_variation) / tx_comp_ratio
    n_spad_req = np.ceil(beam_size / spad_size)
    print(f'Estimated {int(n_spad_req)} SPADs for the {beam_size}um effective beam size ({tx_comp_ratio}x compression)')
    h_angle_subtended = np.rad2deg(np.arctan(n_spad_req * spad_size / (f_rx * 1e3)))
    print(f'Horizontal extent of pixels/beam will subtend {h_angle_subtended:.3f}°')
    # Get distance sense scaling factor
    d_sense_scaling = np.sqrt(TX_eff / (poc_tx_factor * np.sqrt(n_spad_req / n_spad_poc)))
    print(f'Max. relative distance sense value = {d_sense_scaling:.3f}')

    plt.figure(dpi = 100)
    plt.plot(FOV, RI.transpose(), label = 'RI')
    plt.xlabel('HFOV [deg]')
    plt.ylabel('RI')
    plt.grid(visible=True, color='#DDDDDD')
    yl = plt.ylim()
    plt.ylim(top=1.04)
    if np.min(yl) > 0.9:
        plt.ylim(bottom=0.9)
    plt.title(f'width = {max_width:.1f}mm; depth = {max_depth:.1f}mm')

    
    # Make a 2D heat map of distance sense
    d_sense_scaling = 1
    distance_sense = d_sense_scaling * np.sqrt(RI / np.sqrt(RX_RI)) # HFOV variation
    plt.figure(dpi = 100)
    plt.plot(FOV, distance_sense.transpose(), label = 'Distance sense')
    plt.xlabel('HFOV [deg]')
    plt.ylabel('Relative distance sense')
    plt.grid(visible=True, color='#DDDDDD')
    yl = plt.ylim()
    plt.ylim(top=1.04)
    if np.min(yl) > 0.9:
        plt.ylim(bottom=0.9)
    plt.title(f'width = {max_width:.1f}mm; depth = {max_depth:.1f}mm')
# %%
    mirror_height = 80 # [mm]
    lens_v_pitch = 30
    dz_tx_dc = 12
    d_track = 10
    dz_rx_dc = -(lens_v_pitch-dz_tx_dc)
    theta_z = np.arange(-45, 46, 10) # [deg]
    sense_map = []
    # Compute VFOV variation
    for theta_i in theta_z:
        map_row = []
        # Compute vertical RI loss intrinsic to the lens
        vRI_lens = lens_vRI_func(theta_i)
        for d_sense, d_galvo_tx, d_galvo_rx in zip(distance_sense, galvo_dists[0], galvo_dists[1]):
            # Calculate variation after lens
            # TX loss
            dz_tx = ((d_galvo_tx + d_track) * np.tan(np.deg2rad(theta_i))) + dz_tx_dc
            loss_tx = calc_vert_loss_gauss(dz_tx, mirror_height, d_galvo_tx)
            # RX loss
            dz_rx = ((d_galvo_rx + d_track)* np.tan(np.deg2rad(theta_i))) + dz_rx_dc
            loss_rx = calc_vert_loss_rect(dz_rx, mirror_height, lens_height)
            # Distance sense for FOV point
            d_sense_2d = d_sense * np.sqrt((1-loss_tx) * np.sqrt(1-loss_rx) * vRI_lens**(3/2))
            if np.isnan(d_sense_2d): d_sense_2d = 0
            map_row.append(d_sense_2d)
        sense_map.append(map_row)
    sense_map = np.row_stack(sense_map)

    # Generate heat map
    # hfov_step = 4.5
    # plot_idx = np.mod(FOV-4, hfov_step)==0
    # hfov_plot = FOV[plot_idx]
    # sense_plot = sense_map[:, plot_idx]

    hfov_plot = np.arange(-60, 60.1, 10) # [deg]
    interp_func = interp2d(FOV, theta_z, sense_map, kind='cubic')
    sense_plot = interp_func(hfov_plot, theta_z)

    min_val = np.min(sense_plot)
    max_val = 1.0
    colors = [(1, 0, 0, 0.95), (1, 1, 1, 0.95)]  # R -> G -> B with alpha of 0.6
    # n_bins = [3]  # Discretizes the interpolation into bins
    cmap_name = 'custom_div_cmap'

    fig = plt.figure(figsize=(8,4), dpi=300)
    ax = fig.add_subplot(111)
    cm = plt.cm.colors.LinearSegmentedColormap.from_list(cmap_name, colors, N=100)

    cax = ax.imshow(sense_plot, cmap=cm, vmin=0, vmax=1, origin='lower')

    # Loop over data dimensions and create text annotations.
    for i in range(sense_plot.shape[0]):
        for j in range(sense_plot.shape[1]):
            plt.text(j, i, format(sense_plot[i, j], '.2f'),
                    ha="center", va="center", color="k", fontsize=8, fontweight='bold')

    # Add a colorbar 
    # cbar = fig.colorbar(cax)
    # cbar.set_label('Relative distance sense')

    ax.set_xlabel('HFOV [deg]')
    ax.set_ylabel('VFOV [deg]')
    # ax.set_title(f'Distance sense map — {mirror_height}mm mirror height')
    ax.set_title(f'Distance sense map — no WS')


    # Fix ticks
    ax.set_xticks(ax.get_xticks()[1:-1])
    ax.set_yticks(np.arange(0, 10, 1)) #ax.get_yticks()[1:-1]
    ax.set_xticklabels(hfov_plot[ax.get_xticks().astype(int)])
    ax.set_yticklabels(theta_z[np.arange(0, 10, 1)])
# %%
    
def dist_plot(sense_plot, ws_loss, rake_angle):
    # sense_plot *= baseline_dist
    # hfov_step = int(5)
    # # d_hfov = -4
    # label_step = 2
    # hfov_plot = FOV[::hfov_step]
    # sense_plot = sense_map[:, ::hfov_step]
    colors = [(0, 0, 1, 0.6), (1, 1, 1, 0.6)]  # R -> G -> B with alpha of 0.6

    fig = plt.figure(dpi=300)
    ax = fig.add_subplot(111)
    cmap_name = 'custom_div_cmap'
    cm = plt.cm.colors.LinearSegmentedColormap.from_list(cmap_name, colors, N=100)

    cax = ax.imshow(sense_plot*ws_loss, cmap=cm, vmin=150, vmax=300, origin='lower', aspect=0.8)
    ax.set_title(f'rake angle = {rake_angle}deg, PD = 80%, 3% target', fontsize = 10)
    # Loop over data dimensions and create text annotations.
    coef_95_80 = 1.1
    for i in range(sense_plot.shape[0]):
        for j in range(sense_plot.shape[1]):
            plt.text(j, i, format(sense_plot[i, j]*ws_loss[i, j]*coef_95_80*np.sqrt(3/10), '.0f'),
                    ha="center", va="center", color="k", fontsize=8, fontweight='bold')
    ax.set_xlabel('HFOV [deg]')
    ax.set_ylabel('VFOV [deg]')
    # ax.set_title('Distance sense map no WS')

    # Fix ticks
    
    ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
    yticklocs = ax.get_yticks()
    ax.set_yticks(yticklocs[1:-1], theta_z)
    xtick_locs = [i for i in range(0,len(hfov_plot), label_step)]
    ax.set_xticks(xtick_locs)
    ax.set_xticklabels([int(i) for i in hfov_plot[xtick_locs]])
# %%
    # Add a colorbar 
    # cbar = fig.colorbar(cax)
    # cbar.set_label('Relative distance sense')

    

    ###################### Calculation and plots of distance sense

    # Make Distance sense variation plot
    d_sense_scaling = 1.0
    distance_sense = d_sense_scaling * np.sqrt(RI / np.sqrt(RX_RI)) # HFOV variation

    plt.figure(dpi = 100)
    plt.plot(FOV, distance_sense.transpose(), label = 'Distance sense')
    plt.xlabel('HFOV [deg]')
    plt.ylabel('Relative distance sense')
    plt.grid(visible=True, color='#DDDDDD')
    yl = plt.ylim()
    plt.ylim(top=1.04)
    if np.min(yl) > 0.9:
        plt.ylim(bottom=0.9)
    plt.title(f'width = {max_width:.1f}mm; depth = {max_depth:.1f}mm')

    # Make a 2D heat map of distance sense
    theta_z = np.arange(-9, 10, 2) # [deg]
    sense_map = []
    # Compute VFOV variation
    for theta_i in theta_z:
        map_row = []
        # Compute vertical RI loss intrinsic to the lens
        vRI_lens = lens_vRI_func(theta_i)
        for d_sense, d_galvo_tx, d_galvo_rx in zip(distance_sense, galvo_dists[0], galvo_dists[1]):
            # Calculate variation after lens
            # TX loss
            dz_tx = np.abs(d_galvo_tx * np.tan(np.deg2rad(theta_i)))
            loss_tx = calc_vert_loss_gauss(dz_tx, mirror_height, lens_height)
            # RX loss
            dz_rx = np.abs(d_galvo_rx * np.tan(np.deg2rad(theta_i)))
            loss_rx = calc_vert_loss_rect(dz_rx, mirror_height, lens_height)
            # Distance sense for FOV point
            d_sense_2d = d_sense * np.sqrt((1-loss_tx) * np.sqrt(1-loss_rx) * vRI_lens**(3/2))
            if np.isnan(d_sense_2d): d_sense_2d = 0
            map_row.append(d_sense_2d)
        sense_map.append(map_row)
    sense_map = np.row_stack(sense_map)

    dist_baseline = 290 # baseline distance sense for center chnl w/o WS loss considered
    # Generate heat map
    # hfov_step = 6
    # d_hfov = 0
    # label_step = 2
    hfov_step = int(5)
    # d_hfov = -4
    label_step = 2
    hfov_plot = FOV[::hfov_step]
    sense_plot = sense_map[:, ::hfov_step]
    # colors = [(1, 0, 0, 0.95), (1, 1, 1, 0.95)]  # R -> G -> B with alpha of 0.6
    # n_bins = [3]  # Discretizes the interpolation into bins
    

    rake_angle = [60, 45, 30, 25, 20]
    # rake_angle = [25]
    ws_loss = ws_main(hfov = hfov_plot, 
                    vfov = theta_z, 
                    theta_verticals =  rake_angle, # vertical angles of the front window)
                    theta_horizontals = [0],  # horizontal angles of the front window
                    polarization = [0.5, 0.5], # no polarization) otherwise .99,0.01
                    thetaz_deg = [90], # laser rotation angle
                    plot_flag = 1)
    
    coef = np.max(ws_loss[2][0][np.shape(ws_loss[0][0])[0]//2+1]) # Liqun uses 30deg rake angle --> 280m
    # ws_loss /= coef # Normalized to 30deg rake angle

    for i in range(len(rake_angle)):
        dist_plot(sense_plot*dist_baseline, ws_loss[i][0]/coef, rake_angle[i])
    
    fig = plt.figure(figsize=(8,4), dpi=300)
    ax = fig.add_subplot(111)
    cm = plt.cm.colors.LinearSegmentedColormap.from_list(cmap_name, colors, N=100)

    cax = ax.imshow(sense_plot, cmap=cm, vmin=0, vmax=1, origin='lower')
    
    # Loop over data dimensions and create text annotations.
    for i in range(sense_plot.shape[0]):
        for j in range(sense_plot.shape[1]):
            plt.text(j, i, format(sense_plot[i, j]*dist_baseline/(ws_loss[3][0][4][6]/coef), '.0f'),
                    ha="center", va="center", color="k", fontsize=8, fontweight='bold')
    ax.set_xlabel('HFOV [deg]')
    ax.set_ylabel('VFOV [deg]')
    ax.set_title('Distance sense map no WS')

    # Fix ticks
    ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
    yticklocs = ax.get_yticks()
    ax.set_yticks(yticklocs[1:-1], theta_z)
    xtick_locs = [i for i in range(0,len(hfov_plot), label_step)]
    ax.set_xticks(xtick_locs)
    ax.set_xticklabels([int(i) for i in hfov_plot[xtick_locs]])
# %%
