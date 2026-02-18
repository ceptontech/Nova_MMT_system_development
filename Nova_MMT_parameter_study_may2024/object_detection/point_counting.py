import numpy as np
from scipy.spatial import ConvexHull, Delaunay
from scipy.optimize import minimize

# PARAMETERS


# FUNCTION DEFS

def count_points_in_grid(x, z, box_size=(0.1, 0.1), box_offset=(0.0, 0.0), overfill_scan=False):
    # Find the dimensions of the box circumscribing the scan pattern
    x0 = x.min() + box_offset[0]
    z0 = z.min() + box_offset[1]
    Lx = x.max() - x0
    Lz = z.max() - z0

    # Find the max indices for the box grid
    if overfill_scan: # Allow an extra box that extends outside of the rectangle circumscribing the scan pattern
        Nx = np.ceil(Lx / box_size[0]).astype(np.int32)
        Nz = np.ceil(Lz / box_size[1]).astype(np.int32)
    else:
        Nx = np.floor(Lx / box_size[0]).astype(np.int32)
        Nz = np.floor(Lz / box_size[1]).astype(np.int32)

    # Find grid coordinates for each point
    idx_x = np.floor((x - x0) / box_size[0]).astype(np.int32)
    idx_z = np.floor((z - z0) / box_size[1]).astype(np.int32)

    # Filter points outside of max bounds 
    select = (idx_x >= 0) & (idx_x < Nx) & (idx_z >= 0) & (idx_z < Nz)
    idx_x = idx_x[select]
    idx_z = idx_z[select]

    # Instantiate the output count
    pt_count = np.zeros((Nz, Nx))

    # Perform the point count
    np.add.at(pt_count, (idx_z, idx_x), 1)

    # Find box centers
    x_box = x0 + box_size[0] * (0.5 + np.arange(Nx))
    z_box = z0 + box_size[1] * (0.5 + np.arange(Nz))

    return pt_count, x_box, z_box

# Function to make a composite point count map from 
def composite_point_count(x_in, z_in, box_size=(0.1, 0.1), box_offsets=((0., 0.1), (0., 0.1)), overfill_scan=False):
    # Extract box offsets
    x_offsets = box_offsets[0]
    z_offsets = box_offsets[1]

    # Initialize empty arrays for the combined results
    combined_pt_ct = None
    combined_x = np.array([])
    combined_z = np.array([])

    # Loop over z offsets on the outside
    for dz in z_offsets:
        # Initialize temporary arrays for merging results based on x
        temp_pt_ct = None
        temp_x = None

        # Loop over dx values
        for dx in x_offsets:
            # Compute the next point count instance
            pt_ct, x, z = count_points_in_grid(x_in, z_in, box_size=box_size, box_offset=(dx, dz), overfill_scan=overfill_scan)

            # Merge the results based on x
            if temp_pt_ct is None:
                temp_pt_ct = pt_ct
                temp_x = x
            else:
                temp_pt_ct = np.hstack((temp_pt_ct, pt_ct))  # Skip the first column to avoid duplication
                temp_x = np.concatenate((temp_x, x))

        # Sort the temporary results based on x
        sort_indices_x = np.argsort(temp_x)
        temp_x = temp_x[sort_indices_x]
        temp_pt_ct = temp_pt_ct[:, sort_indices_x]

        # Merge the results based on z
        if combined_pt_ct is None:
            combined_pt_ct = temp_pt_ct
            combined_x = temp_x
            combined_z = z
        else:
            combined_pt_ct = np.vstack((combined_pt_ct, temp_pt_ct))  # Skip the first row to avoid duplication
            combined_z = np.concatenate((combined_z, z))

    # Sort the final results based on z
    sort_indices_z = np.argsort(combined_z)
    combined_z = combined_z[sort_indices_z]
    combined_pt_ct = combined_pt_ct[sort_indices_z, :]

    return combined_pt_ct, combined_x, combined_z

# Function to use fraction box stepping to create a high resolution point count map
def fraction_step_point_count(x, z, box_size=(0.1, 0.1), step_numbers=(2, 2), overfill_scan=False):
    # Compute box offset lists
    box_offsets_x = box_size[0] * np.arange(int(step_numbers[0])) / step_numbers[0]
    box_offsets_z = box_size[1] * np.arange(int(step_numbers[1])) / step_numbers[1]

    # Flip offset direction if overfilling is requested
    if overfill_scan:
        box_offsets_x[1:] *= -1
        box_offsets_z[1:] *= -1

    # Call and return appropriate composite map
    return composite_point_count(x, z, box_size=box_size, box_offsets=(box_offsets_x, box_offsets_z), overfill_scan=overfill_scan)

def find_min_count(x, z, data, buffer=0.2):
    # Determine the buffer limits
    x_min, x_max = np.quantile(x, [buffer, 1 - buffer])
    z_min, z_max = np.quantile(z, [buffer, 1 - buffer])
    
    # Filter the data within the buffer limits
    x_filtered = x[(x >= x_min) & (x <= x_max)]
    z_filtered = z[(z >= z_min) & (z <= z_max)]
    data_filtered = data[np.ix_((z >= z_min) & (z <= z_max), (x >= x_min) & (x <= x_max))]
    
    # Find the minimum data value in the filtered data set
    min_value = np.min(data_filtered)
    
    # Identify the indices of the minimum value(s)
    min_indices = np.argwhere(data_filtered == min_value)
    
    # Find the center of the grid
    center_x = (x_max + x_min) / 2
    center_z = (z_max + z_min) / 2
    
    # Find the closest instance of the minimum value to the center of the grid
    min_distances = np.sqrt((x_filtered[min_indices[:, 1]] - center_x)**2 + (z_filtered[min_indices[:, 0]] - center_z)**2)
    closest_index = np.argmin(min_distances)
    closest_x = x_filtered[min_indices[closest_index, 1]]
    closest_z = z_filtered[min_indices[closest_index, 0]]
    
    return min_value, closest_x, closest_z

# Functions to find an inscribed rectangle in the scan pattern that can be used to define the RoI for failure rate analysis
def is_inside_hull(hull, points):
    return hull.find_simplex(points) >= 0

def rectangle_cost(params, hull):
    # Rectangle parameters
    center_x, center_z, width, height = params
    
    # Calculate the corners of the rectangle
    dx = width / 2
    dz = height / 2
    
    corners = np.array([
        [center_x + dx, center_z + dz],
        [center_x - dx, center_z + dz],
        [center_x - dx, center_z - dz],
        [center_x + dx, center_z - dz]
    ])
    
    # Penalty for corners outside the hull
    penalty = np.sum(~is_inside_hull(hull, corners)) * 1e6
    
    # Negative area (since we want to maximize area)
    return -(width * height) + penalty

def find_largest_inscribed_rectangle(x, z):
    points = np.column_stack((x, z))
    hull = Delaunay(points)
    
    # Initial guess for the rectangle parameters
    initial_guess = [np.mean(x), np.mean(z), 1.0, 1.0]
    
    # Bounds for the parameters: center, width, height
    bounds = [(None, None), (None, None), (0, None), (0, None)]
    
    # Optimize to find the largest rectangle
    result = minimize(rectangle_cost, initial_guess, args=(hull,), bounds=bounds)
    
    center_x, center_z, width, height = result.x
    return (center_x, center_z), width, height
    

# Function to find the failure rates within an RoI at different numbers of points required
def calc_failure_rates(x, z, x_box, z_box, pt_count, min_points=(6,), roi_scale=0.9):
    # Find the RoI rectangle inscribed in the scan pattern
    roi_center, roi_width, roi_height = find_largest_inscribed_rectangle(x, z)

    # Scale the RoI size
    roi_width *= roi_scale
    roi_height *= roi_scale

    # Filter points for those inside the RoI
    idx_filter = np.ix_((z_box >= (roi_center[1] - roi_height/2)) & (z_box <= (roi_center[1] + roi_height/2)), 
                        (x_box >= (roi_center[0] - roi_width/2)) & (x_box <= (roi_center[0] + roi_width/2)))
    pt_count_filtered = pt_count[idx_filter]
    N_meas = np.size(pt_count_filtered)

    # Compute the failure rates for each minimum point requirement
    fail_rates = np.array([np.sum(pt_count_filtered < min_pt_i) / N_meas for min_pt_i in min_points])

    return fail_rates, roi_center, (roi_width, roi_height)

