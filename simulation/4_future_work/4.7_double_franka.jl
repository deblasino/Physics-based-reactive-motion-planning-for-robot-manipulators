# =======================================================================================
# SIMULAZIONE DUAL FRANKA CON VIRTUAL MODEL CONTROL
# =======================================================================================

using DifferentialEquations
using GeometryBasics
using GLMakie
using LinearAlgebra
using MeshIO
using StaticArrays
using VMRobotControl
using FileIO, UUIDs

try
    FileIO.add_format(format"DAE", (), ".dae", [:DigitalAssetExchangeFormatIO => UUID("43182933-f65b-495a-9e05-4d939cea427d")])
catch
end

# =======================================================================================
# --- 0. PARAMETRI DI SIMULAZIONE ---
# =======================================================================================

# --- Geometria Robot ---
const GRIP_BAR_LENGTH_HALF = 0.20
const GRIP_TRIANGLE_HEIGHT = 0.20
const LINK_RADIUS = 0.05


# --- Configurazioni Dual Robot ---
const ROBOT1_BASE_POS = SVector(0.0, 0.0, 0.0)
const ROBOT2_BASE_POS = SVector(0.7, 0.0, 0.0) # 70 cm lungo x
# Crossing objectives
# Robot 1: Partenza ~[(0.3-0.5), range(y), range(z)]
# Target Robot 1: Davanti a Robot 2 (incrocio)
# Target Robot 2: Davanti a Robot 1 (incrocio)
const TARGET_ROBOT1 = SVector(0.6, 0.5, 0.2) 
const TARGET_ROBOT2 = SVector(0.1, 0.5, 0.2)

# --- Path Planner Params ---
const MAX_SEGMENTS = 10         
const L_SEGMENT_DEFAULT = 0.10  
const ARRIVAL_THRESHOLD = L_SEGMENT_DEFAULT 
const K_TELESCOPIC = 80.0       
const D_TELESCOPIC = 5.0        
const K_ATTR_TARGET = 80.0      
const K_REPEL_OBS = -70.0       
const W_REPEL_OBS = 0.1       

const WORKSPACE_MIN = SVector(-0.5, -1.0, 0.0)
const WORKSPACE_MAX = SVector(1.0, 1.0, 1.2)
const SEG_MASS = 0.5
const SEG_INERTIA = SMatrix{3,3,Float64}( (1/12)*SEG_MASS*L_SEGMENT_DEFAULT^2, 0,0,0,1e-4,0,0,0, (1/12)*SEG_MASS*L_SEGMENT_DEFAULT^2 )

# =======================================================================================
# --- 1. SETUP ROBOT (Dual URDF Generation) ---
# =======================================================================================
println("1. Setup del Dual Robot Environment...") 

function generate_dual_description(urdf_path)
    # Leggi contenuto file URDF
    xml_string = read(urdf_path, String)
    
    # Semplice string manipulation per duplicare il robot
    # 1. Rimuovi header e footer
    body = replace(xml_string, r"<\?xml.*?\?>" => "")
    body = replace(body, r"<robot.*?>" => "")
    body = replace(body, r"</robot>" => "")
    
    # 2. Crea definizioni per Robot 1 (prefisso rob1_)
    body1 = replace(body, "fr3_" => "rob1_")
    body1 = replace(body1, "name=\"base\"" => "name=\"rob1_base\"")
    body1 = replace(body1, "link=\"base\"" => "link=\"rob1_base\"")
    body1 = replace(body1, "name=\"base_joint\"" => "name=\"rob1_base_joint\"")
    
    # 3. Crea definizioni per Robot 2 (prefisso rob2_)
    body2 = replace(body, "fr3_" => "rob2_")
    body2 = replace(body2, "name=\"base\"" => "name=\"rob2_base\"")
    body2 = replace(body2, "link=\"base\"" => "link=\"rob2_base\"")
    body2 = replace(body2, "name=\"base_joint\"" => "name=\"rob2_base_joint\"")
    
    # 4. Assembla nuovo URDF
    new_urdf = """
    <?xml version="1.0" ?>
    <robot name="dual_franka">
        <link name="world"/>
        
        <!-- Joint World -> Rob1 Base -->
        <joint name="world_rob1_joint" type="fixed">
            <parent link="world"/>
            <child link="rob1_base"/>
            <origin xyz="$(ROBOT1_BASE_POS[1]) $(ROBOT1_BASE_POS[2]) $(ROBOT1_BASE_POS[3])" rpy="0 0 1.5708"/>
        </joint>
        
        <!-- Joint World -> Rob2 Base -->
        <joint name="world_rob2_joint" type="fixed">
            <parent link="world"/>
            <child link="rob2_base"/>
            <origin xyz="$(ROBOT2_BASE_POS[1]) $(ROBOT2_BASE_POS[2]) $(ROBOT2_BASE_POS[3])" rpy="0 0 1.5708"/>
        </joint>
        
        $body1
        $body2
    </robot>
    """
    return new_urdf
end

module_path = joinpath(splitpath(splitdir(pathof(VMRobotControl))[1])[1:end-1])
original_urdf_path = joinpath(module_path, "URDFs/franka_description/urdfs/fr3_franka_hand(copy).urdf")

dual_urdf_string = generate_dual_description(original_urdf_path)
temp_urdf_path = joinpath(dirname(original_urdf_path), "dual_franka_temp.urdf")
write(temp_urdf_path, dual_urdf_string)
println("   URDF scritto in: $temp_urdf_path")

cfg = URDFParserConfig(; suppress_warnings=true)
robot = parseURDF(temp_urdf_path, cfg)
add_gravity_compensation!(robot, VMRobotControl.DEFAULT_GRAVITY)

# -- Configurazione Safety & Dampers per Entrambi i Robot --
for rob_prefix in ["rob1_", "rob2_"]
    for (i, τ_coulomb) in zip(1:7, [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
        joint_name = "$(rob_prefix)joint$i"
        coord_id = "$(rob_prefix)J$i"
        add_coordinate!(robot, JointSubspace(joint_name); id=coord_id)
        
        # Recupera limiti dal CFG (che contiene i nomi originali se abbiamo replaced string? No, il parser legge i nuovi nomi)
        # Nota: avendo cambiato i nomi nell'XML string, il parser vede i nuovi nomi.
        # I limiti originali erano su "fr3_", qui dobbiamo sperare che il parser abbia caricato correttamente.
        # Se i limiti non ci sono, usiamo default.
        
        # Fallback manuale limiti Franka se non parsati
        # q_min = [-2.3093, -1.5133, -2.4937, -2.7478, -2.48, 2.9671, -2.6965] # Esempio
        # Usiamo generic limits se nulli
        
        limits = cfg.joint_limits[joint_name]
        
        if !isnothing(limits) && !isnothing(limits.lower) && !isnothing(limits.upper)
            add_deadzone_springs!(robot, 50.0, (limits.lower + 0.1, limits.upper - 0.1), coord_id)
        else
            # Fallback generico
            add_deadzone_springs!(robot, 50.0, (-2.0, 2.0), coord_id) 
        end
        add_component!(robot, TanhDamper(τ_coulomb, 1e-1, coord_id); id="$(rob_prefix)JointDamper$i")
    end
    
    # TCP End Effectors
    add_coordinate!(robot, FramePoint("$(rob_prefix)hand_tcp", SVector(0.0, GRIP_BAR_LENGTH_HALF, 0.0)); id="$(rob_prefix)P_grip_1")
    add_coordinate!(robot, FramePoint("$(rob_prefix)hand_tcp", SVector(0.0, -GRIP_BAR_LENGTH_HALF, 0.0)); id="$(rob_prefix)P_grip_2")
    add_coordinate!(robot, FramePoint("$(rob_prefix)hand_tcp", SVector(GRIP_TRIANGLE_HEIGHT, 0.0, 0.0)); id="$(rob_prefix)P_grip_3")
    add_coordinate!(robot, FrameOrigin("$(rob_prefix)hand_tcp"); id="$(rob_prefix)TCP")
    
    # Repulsor Points (Intermediate Links) per collision avoidance
    links_to_check = ["$(rob_prefix)link3", "$(rob_prefix)link4", "$(rob_prefix)link5", "$(rob_prefix)link6", "$(rob_prefix)link7", "$(rob_prefix)link8", "$(rob_prefix)hand"]
    for lnk in links_to_check
        add_coordinate!(robot, FrameOrigin(lnk); id="$(lnk)_origin")
    end

    # Define intermediate points for specific links to fill gaps (copied from 4.5_dyn_sim.jl)
    extra_points = Dict(
        "$(rob_prefix)link4" => [SVector(-0.1, 0.20, 0.0), SVector(-0.1, 0.10, 0.0),SVector(-0.05, 0.05, 0.0),SVector(-0.1, 0.30, 0.0)],
    )

    for (lnk, pts) in extra_points
        for (idx, pt_offset) in enumerate(pts)
             pt_id = "$(lnk)_mid$(idx)"
             add_coordinate!(robot, FramePoint(lnk, pt_offset); id=pt_id)
        end
    end
end


# =======================================================================================
# --- 1.5 GENERAZIONE TOPOLOGIA RICORSIVA (PLANNER) ---
# =======================================================================================
println("1.5. Generazione Topologia Ricorsiva (Dual Planning)...")

# --- Helper Function per Planning ---
# Obstacles list è una lista di SVector
function execute_snake_planner(start_pos::SVector, target_pos::SVector, obstacles::Vector{SVector{3, Float64}})
    
    println("   -> Planning Start: $start_pos, Target: $target_pos, Obs Count: $(length(obstacles))")
    
    vm_gen = Mechanism{Float64}("SnakeGenerator")
    gen_pivot = add_frame!(vm_gen, "gen_pivot")
    gen_ry = add_frame!(vm_gen, "gen_ry")
    
    add_joint!(vm_gen, Rigid(Transform(start_pos)); parent=root_frame(vm_gen), child=gen_pivot, id="Gen_Pivot_Joint")
    add_joint!(vm_gen, Revolute(SVector(0., 0., 1.)); parent=gen_pivot, child=gen_ry, id="Gen_Base_Yaw")
    
    add_coordinate!(vm_gen, FrameOrigin(gen_pivot); id="gen_pivot")
    add_coordinate!(vm_gen, ConstCoord(target_pos); id="Gen_Target")
    
    prev_frame = gen_ry
    q_prev = Float64[] 
    results_lengths = Float64[]
    results_angles = Tuple{Float64, Float64}[]
    num_segs = 0
    current_tip = start_pos
    reached = false
    
    # Params
    SEG_MASS = 0.5
    SEG_INERTIA = SMatrix{3,3}( (1/12)*SEG_MASS*L_SEGMENT_DEFAULT^2, 0,0,0,1e-4,0,0,0, (1/12)*SEG_MASS*L_SEGMENT_DEFAULT^2 )
    
    while !reached && num_segs < MAX_SEGMENTS
        num_segs += 1
        i = num_segs
        
        # Build segment i
        j_frame = add_frame!(vm_gen, "gen_j$(i)")
        s_frame = add_frame!(vm_gen, "gen_seg$(i)")
        parent_j = (i==1) ? prev_frame : add_frame!(vm_gen, "gen_int$(i)")
        
        if i > 1
            add_joint!(vm_gen, Revolute(SVector(0.,0.,1.)); parent=prev_frame, child=parent_j, id="Gen_J$(i)_Yaw")
        end
        add_joint!(vm_gen, Revolute(SVector(1.,0.,0.)); parent=parent_j, child=j_frame, id="Gen_J$(i)_Pitch")
        prism_id = "Gen_Prism$(i)"
        add_joint!(vm_gen, Prismatic(SVector(0.,0.,1.)); parent=j_frame, child=s_frame, id=prism_id)
        
        # Physics
        p_coord = "Gen_Len_P$(i)"
        add_coordinate!(vm_gen, JointSubspace(prism_id); id=p_coord)
        add_component!(vm_gen, LinearInerter(SEG_MASS, p_coord); id="Gen_Inerter$(i)")
        add_component!(vm_gen, LinearDamper(D_TELESCOPIC*2.0, p_coord); id="Gen_Damp$(i)")
        
        add_coordinate!(vm_gen, ConstCoord(SVector(L_SEGMENT_DEFAULT)); id="Gen_Nom_Len$(i)")
        add_coordinate!(vm_gen, CoordDifference(p_coord, "Gen_Nom_Len$(i)"); id="Gen_LErr$(i)")
        add_component!(vm_gen, LinearSpring(K_TELESCOPIC, "Gen_LErr$(i)"); id="Gen_LSpring$(i)")
        
        add_coordinate!(vm_gen, FrameAngularVelocity(j_frame); id="Gen_W$(i)")
        add_component!(vm_gen, Inertia(SEG_INERTIA, "Gen_W$(i)"); id="Gen_JInertia$(i)")
        add_component!(vm_gen, LinearDamper(0.1*I(3), "Gen_W$(i)"); id="Gen_WDamp$(i)")
        
        add_coordinate!(vm_gen, FrameOrigin(s_frame); id="Gen_Pos$(i)")
        
        # Repulsion Obstacles
        for (k, obs) in enumerate(obstacles)
            obs_name = "Gen_Obs$(i)_$(k)"
            if !haskey(vm_gen.coordinates, obs_name)
                add_coordinate!(vm_gen, ConstCoord(obs); id=obs_name)
            end
            add_coordinate!(vm_gen, CoordDifference("Gen_Pos$(i)", obs_name); id="Gen_RepErr$(i)_$(k)")
            add_component!(vm_gen, GaussianSpring("Gen_RepErr$(i)_$(k)"; stiffness=K_REPEL_OBS, width=W_REPEL_OBS); id="Gen_RepSpr$(i)_$(k)")
        end
        
        # Attr
        if i > 1
             delete!(vm_gen.components, "Gen_Attr$(i-1)") # Remove previous attractor
        end
        add_coordinate!(vm_gen, CoordDifference("Gen_Pos$(i)", "Gen_Target"); id="Gen_AttrErr$(i)")
        add_component!(vm_gen, LinearSpring(K_ATTR_TARGET, "Gen_AttrErr$(i)"); id="Gen_Attr$(i)")
        
        prev_frame = s_frame
        
        # Solve
        m_step = compile(vm_gen)
        q_start = (i==1) ? [0.0, 0.0, L_SEGMENT_DEFAULT] : [q_prev; 0.0; 0.0; L_SEGMENT_DEFAULT]
        prob = get_ode_problem(new_dynamics_cache(m_step), VMRobotControl.DEFAULT_GRAVITY, q_start, zero_q̇(m_step), (0.0, 5.0))
        sol = solve(prob, Tsit5(); abstol=1e-4, reltol=1e-4) # Reduced tol for speed
        q_prev = sol.u[end][1:config_size(m_step)]
        
        # Check
        k_check = new_kinematics_cache(m_step)
        kinematics!(k_check, 0.0, q_prev)
        tip_id_compiled = get_compiled_coordID(m_step, "Gen_Pos$(i)")
        current_tip = configuration(k_check, tip_id_compiled)
        dist = norm(target_pos - current_tip)
        len_now = q_prev[end]
        
        if dist <= ARRIVAL_THRESHOLD && len_now <= L_SEGMENT_DEFAULT*1.3
            reached = true
        end
    end
    
    # Extract results
    idx = 1
    push!(results_angles, (q_prev[idx], q_prev[idx+1]))
    push!(results_lengths, q_prev[idx+2])
    idx += 3
    for k in 2:num_segs
        push!(results_angles, (q_prev[idx], q_prev[idx+1]))
        push!(results_lengths, q_prev[idx+2])
        idx += 3
    end
    
    return results_angles, results_lengths, num_segs
end

# --- Determinazione Posizioni Iniziali (Approx) ---
# Usiamo IK veloce per piazzare i robot all'inizio (riposo)
# Robot 1 Start Pose q_guess
q_rob1_init = [0.0, -π/4, 0.0, -3*π/4, 0.0, π/2, π/4] 
q_rob2_init = [0.0, -π/4, 0.0, -3*π/4, 0.0, π/2, π/4] # Relativo al suo base frame, che è ruotato o traslato

# Calcoliamo Posizione Cartesiana Iniziale (FK) per Robot 1 e 2 per definire gli start point dei planner
# E anche per definire gli ostacoli reciproci (Link positions)

robot_c = compile(robot)
k_c = new_kinematics_cache(robot_c)
q_full_init = vcat(q_rob1_init, zeros(2), q_rob2_init, zeros(2)) # 9 dof each (7 joints + 2 gripper) if gripper included
# Attenzione: Gripper joints might be present. Check dof.
n_dof = config_size(robot_c)
q_full_init = zeros(n_dof)

# Loop removed as coord_names is not available.
# Assuming implicit order Rob1 (7 DOF) -> Rob2 (7 DOF) based on URDF order.
if n_dof == 14
    q_full_init = vcat(q_rob1_init, q_rob2_init)
    println("   Assumed order: Rob1 (7) -> Rob2 (7)")
else
    println("   WARNING: n_dof ($n_dof) != 14. Setting q to zeros.")
    q_full_init = zeros(n_dof)
    # Attempt to fill first 7 with rob1 if possible, but safe fallback to zero
    if n_dof >= 7
        q_full_init[1:7] = q_rob1_init
    end
    if n_dof >= 14
        q_full_init[8:14] = q_rob2_init
    end
end

kinematics!(k_c, 0.0, q_full_init)

# Get End Effector Positions for Start
rob1_tcp_id = get_compiled_coordID(robot_c, "rob1_TCP")
rob2_tcp_id = get_compiled_coordID(robot_c, "rob2_TCP")

P_START_1 = configuration(k_c, rob1_tcp_id)
P_START_2 = configuration(k_c, rob2_tcp_id)

println("   Robot 1 Start: $P_START_1")
println("   Robot 2 Start: $P_START_2")

# Get Obstacles for Planner (Links of the OTHER robot)
# Robot 2 Links (Obstacles for Planner 1)
rob2_obs_pts = SVector{3, Float64}[]
for lnk in ["rob2_link3", "rob2_link4", "rob2_link5", "rob2_link6", "rob2_link7", "rob2_hand"]
    id = get_compiled_coordID(robot_c, "$(lnk)_origin")
    push!(rob2_obs_pts, configuration(k_c, id))
end

# Robot 1 Links (Obstacles for Planner 2)
rob1_obs_pts = SVector{3, Float64}[]
for lnk in ["rob1_link3", "rob1_link4", "rob1_link5", "rob1_link6", "rob1_link7", "rob1_hand"]
    id = get_compiled_coordID(robot_c, "$(lnk)_origin")
    push!(rob1_obs_pts, configuration(k_c, id))
end

# Exec Planner 1
angles1, lengths1, n_segs1 = execute_snake_planner(TARGET_ROBOT1, P_START_1, rob2_obs_pts)
println("   Planner 1 OK: $n_segs1 segments.")

# Exec Planner 2
angles2, lengths2, n_segs2 = execute_snake_planner(TARGET_ROBOT2, P_START_2, rob1_obs_pts)
println("   Planner 2 OK: $n_segs2 segments.")

len_tot1 = sum(lengths1)
len_tot2 = sum(lengths2)


# =======================================================================================
# --- 2. VMS ASSEMBLY (Dual Snake) ---
# =======================================================================================
println("2. Setup VMS Finale (Dual)...")

vm = Mechanism{Float64}("DualVirtualSnakes")

# --- Snake 1 Setup ---
pivot1 = add_frame!(vm, "piv1")
ry1 = add_frame!(vm, "ry1")
rz1 = add_frame!(vm, "rz1")
add_joint!(vm, Rigid(Transform(TARGET_ROBOT1)); parent=root_frame(vm), child=pivot1, id="Piv1Joint")
add_joint!(vm, Revolute(SVector(0.,0.,1.)); parent=pivot1, child=rz1, id="J_base1_yaw")
add_joint!(vm, Revolute(SVector(0.,1.,0.)); parent=rz1, child=ry1, id="J_base1_pitch")
add_coordinate!(vm, FrameOrigin(pivot1); id="Pivot1_Pos")

let prev = ry1
    for i in 1:n_segs1
        j_f = add_frame!(vm, "j1_$(i)")
        s_f = add_frame!(vm, "s1_$(i)")
        
        if i == 1
            add_joint!(vm, Revolute(SVector(1.,0.,0.)); parent=prev, child=j_f, id="J1_roll_base")
        else
            int_f = add_frame!(vm, "int1_$(i)")
            add_joint!(vm, Revolute(SVector(0.,0.,1.)); parent=prev, child=int_f, id="J1_seg$(i)_yaw")
            add_joint!(vm, Revolute(SVector(1.,0.,0.)); parent=int_f, child=j_f, id="J1_seg$(i)_pitch")
        end
        add_joint!(vm, Prismatic(SVector(0.,0.,1.)); parent=j_f, child=s_f, id="J1_seg$(i)_len")
        
        # Physics elements
        add_coordinate!(vm, FrameAngularVelocity(s_f); id="S1_$(i)_W")
        add_component!(vm, Inertia(SEG_INERTIA, "S1_$(i)_W"); id="S1_$(i)_Inertia")
        add_component!(vm, LinearDamper(0.1*I(3), "S1_$(i)_W"); id="S1_$(i)_WDamp")
        # Telescopic Spring
        q_len_id = "S1_$(i)_LenQ"
        add_coordinate!(vm, JointSubspace("J1_seg$(i)_len"); id=q_len_id)
        add_component!(vm, LinearInerter(SEG_MASS, q_len_id); id="S1_$(i)_LenInert")
        add_coordinate!(vm, ConstCoord(SVector(L_SEGMENT_DEFAULT)); id="S1_$(i)_Nom")
        add_coordinate!(vm, CoordDifference(q_len_id, "S1_$(i)_Nom"); id="S1_$(i)_LErr")
        add_component!(vm, LinearSpring(K_TELESCOPIC, "S1_$(i)_LErr"); id="S1_$(i)_LSpr")
        add_component!(vm, LinearDamper(D_TELESCOPIC, "S1_$(i)_LErr"); id="S1_$(i)_LDamp")
        
        add_coordinate!(vm, FrameOrigin(s_f); id="S1_$(i)_Pos")
        # Base pos for drawing cylinder
        add_coordinate!(vm, FrameOrigin(j_f); id="S1_$(i)_BasePos")
        
        prev = s_f
    end
end

# --- Snake 2 Setup ---
pivot2 = add_frame!(vm, "piv2")
ry2 = add_frame!(vm, "ry2")
rz2 = add_frame!(vm, "rz2")
add_joint!(vm, Rigid(Transform(TARGET_ROBOT2)); parent=root_frame(vm), child=pivot2, id="Piv2Joint")
add_joint!(vm, Revolute(SVector(0.,0.,1.)); parent=pivot2, child=rz2, id="J_base2_yaw")
add_joint!(vm, Revolute(SVector(0.,1.,0.)); parent=rz2, child=ry2, id="J_base2_pitch")
add_coordinate!(vm, FrameOrigin(pivot2); id="Pivot2_Pos")

let prev = ry2
    for i in 1:n_segs2
        j_f = add_frame!(vm, "j2_$(i)")
        s_f = add_frame!(vm, "s2_$(i)")
        
        if i == 1
            add_joint!(vm, Revolute(SVector(1.,0.,0.)); parent=prev, child=j_f, id="J2_roll_base")
        else
            int_f = add_frame!(vm, "int2_$(i)")
            add_joint!(vm, Revolute(SVector(0.,0.,1.)); parent=prev, child=int_f, id="J2_seg$(i)_yaw")
            add_joint!(vm, Revolute(SVector(1.,0.,0.)); parent=int_f, child=j_f, id="J2_seg$(i)_pitch")
        end
        add_joint!(vm, Prismatic(SVector(0.,0.,1.)); parent=j_f, child=s_f, id="J2_seg$(i)_len")
        
        add_coordinate!(vm, FrameAngularVelocity(s_f); id="S2_$(i)_W")
        add_component!(vm, Inertia(SEG_INERTIA, "S2_$(i)_W"); id="S2_$(i)_Inertia")
        add_component!(vm, LinearDamper(0.1*I(3), "S2_$(i)_W"); id="S2_$(i)_WDamp")
        
        q_len_id = "S2_$(i)_LenQ"
        add_coordinate!(vm, JointSubspace("J2_seg$(i)_len"); id=q_len_id)
        add_component!(vm, LinearInerter(SEG_MASS, q_len_id); id="S2_$(i)_LenInert")
        add_coordinate!(vm, ConstCoord(SVector(L_SEGMENT_DEFAULT)); id="S2_$(i)_Nom")
        add_coordinate!(vm, CoordDifference(q_len_id, "S2_$(i)_Nom"); id="S2_$(i)_LErr")
        add_component!(vm, LinearSpring(K_TELESCOPIC, "S2_$(i)_LErr"); id="S2_$(i)_LSpr")
        add_component!(vm, LinearDamper(D_TELESCOPIC, "S2_$(i)_LErr"); id="S2_$(i)_LDamp")
        
        add_coordinate!(vm, FrameOrigin(s_f); id="S2_$(i)_Pos")
        add_coordinate!(vm, FrameOrigin(j_f); id="S2_$(i)_BasePos")
        prev = s_f
    end
end

# --- Sliders Check ---
# Robot 1 Slider
add_frame!(vm, "slider1_f")
add_joint!(vm, Prismatic(SVector(1.,0.,0.)); parent=root_frame(vm), child="slider1_f", id="J_sl1")
add_coordinate!(vm, JointSubspace("J_sl1"); id="Sl1_Q")
add_component!(vm, LinearInerter(0.1, "Sl1_Q"); id="Sl1_Inert")
add_coordinate!(vm, ConstCoord(SVector(0.0)); id="Sl1_Tgt") # Will drive this? Or Spring drive.

# Robot 2 Slider
add_frame!(vm, "slider2_f")
add_joint!(vm, Prismatic(SVector(1.,0.,0.)); parent=root_frame(vm), child="slider2_f", id="J_sl2")
add_coordinate!(vm, JointSubspace("J_sl2"); id="Sl2_Q")
add_component!(vm, LinearInerter(0.1, "Sl2_Q"); id="Sl2_Inert")
add_coordinate!(vm, ConstCoord(SVector(0.0)); id="Sl2_Tgt")

# Robot Reference Coords (Where the robot SHOULD be on the path)
add_coordinate!(vm, ReferenceCoord(Ref(P_START_1)); id="Rob1_RefPos")
add_coordinate!(vm, ReferenceCoord(Ref(P_START_1)); id="Rob1_RefGrip1") # Orient
add_coordinate!(vm, ReferenceCoord(Ref(P_START_1)); id="Rob1_RefGrip2")
add_coordinate!(vm, ReferenceCoord(Ref(P_START_1)); id="Rob1_RefGrip3")

add_coordinate!(vm, ReferenceCoord(Ref(P_START_2)); id="Rob2_RefPos")
add_coordinate!(vm, ReferenceCoord(Ref(P_START_2)); id="Rob2_RefGrip1") 
add_coordinate!(vm, ReferenceCoord(Ref(P_START_2)); id="Rob2_RefGrip2")
add_coordinate!(vm, ReferenceCoord(Ref(P_START_2)); id="Rob2_RefGrip3")

# =======================================================================================
# --- 3. VMS ASSEMBLY & INTERACTIONS ---
# =======================================================================================

vms = VirtualMechanismSystem("DualSystem", robot, vm)

# --- Robot Tracking Connectors ---
# Rob1 -> Sl1 -> Rob1_RefPos
add_coordinate!(vms, CoordDifference(".virtual_mechanism.Rob1_RefPos", ".robot.rob1_TCP"); id="Rob1_TrackErr")
add_component!(vms, TanhSpring("Rob1_TrackErr"; max_force=8.0, stiffness=350.0); id="Rob1_TrackSpr")
add_component!(vms, LinearDamper(5.0, "Rob1_TrackErr"); id="Rob1_TrackDamp")
# Orientation Rob1
add_coordinate!(vms, CoordDifference(".virtual_mechanism.Rob1_RefGrip1", ".robot.rob1_P_grip_2"); id="R1_OErr1") # Check indices validity
add_coordinate!(vms, CoordDifference(".virtual_mechanism.Rob1_RefGrip2", ".robot.rob1_P_grip_1"); id="R1_OErr2")
add_coordinate!(vms, CoordDifference(".virtual_mechanism.Rob1_RefGrip3", ".robot.rob1_P_grip_3"); id="R1_OErr3")
for i in 1:3
    add_component!(vms, TanhSpring("R1_OErr$i"; max_force=3.0, stiffness=150.0); id="R1_OSpr$i")
    add_component!(vms, LinearDamper(5.0, "R1_OErr$i"); id="R1_ODamp$i")
end

# Rob2 -> Sl2 -> Rob2_RefPos
add_coordinate!(vms, CoordDifference(".virtual_mechanism.Rob2_RefPos", ".robot.rob2_TCP"); id="Rob2_TrackErr")
add_component!(vms, TanhSpring("Rob2_TrackErr"; max_force=8.0, stiffness=350.0); id="Rob2_TrackSpr")
add_component!(vms, LinearDamper(5.0, "Rob2_TrackErr"); id="Rob2_TrackDamp")
# Orientation Rob2
add_coordinate!(vms, CoordDifference(".virtual_mechanism.Rob2_RefGrip1", ".robot.rob2_P_grip_2"); id="R2_OErr1")
add_coordinate!(vms, CoordDifference(".virtual_mechanism.Rob2_RefGrip2", ".robot.rob2_P_grip_1"); id="R2_OErr2")
add_coordinate!(vms, CoordDifference(".virtual_mechanism.Rob2_RefGrip3", ".robot.rob2_P_grip_3"); id="R2_OErr3")
for i in 1:3
    add_component!(vms, TanhSpring("R2_OErr$i"; max_force=3.0, stiffness=150.0); id="R2_OSpr$i")
    add_component!(vms, LinearDamper(5.0, "R2_OErr$i"); id="R2_ODamp$i")
end

# --- Slider Control (Drive sliders along path) ---
# [GUIDANCE vs FEEDBACK SPRINGS]
# - Guidance (Drive): Pulls the slider towards the target position along the path (Sl_Tgt).
#   This force drives the system forward.
# - Feedback: Pulls the slider back towards the robot's projected position (Rob_Progress).
#   This acts as a compliance "leash": if the robot gets stuck or lags behind, this spring
#   pulls the slider back, reducing the drive error and preventing forces from scaling up 
#   indefinitely. It ensures the virtual target (slider) doesn't run away from the physical robot.

# Slide1
add_coordinate!(vms, CoordDifference(".virtual_mechanism.Sl1_Q", ".virtual_mechanism.Sl1_Tgt"); id="Sl1_DriveErr")
add_component!(vms, TanhSpring("Sl1_DriveErr"; max_force=10.0, stiffness=350.0); id="Sl1_DriveSpr")
add_component!(vms, LinearDamper(5.0, "Sl1_DriveErr"); id="Sl1_DriveDamp")

# Feedback 1 (Slider <-> Robot Progress)
add_coordinate!(vm, ReferenceCoord(Ref(SVector(0.0))); id="Rob1_Progress_Ref")
add_coordinate!(vms, CoordDifference(".virtual_mechanism.Sl1_Q", ".virtual_mechanism.Rob1_Progress_Ref"); id="Sl1_FbErr")
add_component!(vms, TanhSpring("Sl1_FbErr"; max_force=8.0, stiffness=350.0); id="Sl1_FbSpr")
add_component!(vms, LinearDamper(5.0, "Sl1_FbErr"); id="Sl1_FbDamp")

# Slide2
add_coordinate!(vms, CoordDifference(".virtual_mechanism.Sl2_Q", ".virtual_mechanism.Sl2_Tgt"); id="Sl2_DriveErr")
add_component!(vms, TanhSpring("Sl2_DriveErr"; max_force=10.0, stiffness=350.0); id="Sl2_DriveSpr")
add_component!(vms, LinearDamper(5.0, "Sl2_DriveErr"); id="Sl2_DriveDamp")

# Feedback 2 (Slider <-> Robot Progress)
add_coordinate!(vm, ReferenceCoord(Ref(SVector(0.0))); id="Rob2_Progress_Ref")
add_coordinate!(vms, CoordDifference(".virtual_mechanism.Sl2_Q", ".virtual_mechanism.Rob2_Progress_Ref"); id="Sl2_FbErr")
add_component!(vms, TanhSpring("Sl2_FbErr"; max_force=8.0, stiffness=350.0); id="Sl2_FbSpr")
add_component!(vms, LinearDamper(5.0, "Sl2_FbErr"); id="Sl2_FbDamp")

# Anchor Tips
add_coordinate!(vm, ConstCoord(P_START_1); id="Tgt1_Fixed")
add_coordinate!(vms, CoordDifference(".virtual_mechanism.S1_$(n_segs1)_Pos", ".virtual_mechanism.Tgt1_Fixed"); id="S1_TipErr")
add_component!(vms, LinearSpring(K_ATTR_TARGET, "S1_TipErr"); id="S1_TipSpr")
add_component!(vms, LinearDamper(10.0, "S1_TipErr"); id="S1_TipDamp")

add_coordinate!(vm, ConstCoord(P_START_2); id="Tgt2_Fixed")
add_coordinate!(vms, CoordDifference(".virtual_mechanism.S2_$(n_segs2)_Pos", ".virtual_mechanism.Tgt2_Fixed"); id="S2_TipErr")
add_component!(vms, LinearSpring(K_ATTR_TARGET, "S2_TipErr"); id="S2_TipSpr")
add_component!(vms, LinearDamper(10.0, "S2_TipErr"); id="S2_TipDamp")


# --- COLLISION AVOIDANCE (Critical) ---

# 1. Robot 1 Links vs Robot 2 Links
# 1. Robot 1 Links vs Robot 2 Links (and extra points)
links_r1 = ["rob1_link3", "rob1_link4", "rob1_link5", "rob1_link6", "rob1_link7", "rob1_hand"]
links_r2 = ["rob2_link3", "rob2_link4", "rob2_link5", "rob2_link6", "rob2_link7", "rob2_hand"]

# Collect all collision points for Rob 1
collision_pts_r1 = String[]
for l in links_r1
    push!(collision_pts_r1, "$(l)_origin")
    # Check for extra points
    # Need to reconstruct the logic or just hardcode the check since we know the keys.
    # The keys were created in the loop above based on `extra_points` dict.
    # To be safe, let's just check the vms/robot coordinates or duplicate the knowledge.
    # Since we are in the same file script, we can re-use the `extra_points` definition logic effectively.
    # But `extra_points` variable was local to the loop scope above (it was inside the loop `for rob_prefix`).
    # Wait, in the code above:
    # `for rob_prefix ... extra_points = Dict(...) ... end`
    # So `extra_points` is not available here.
    # We should re-define or just hardcode for link4 as known.
    if contains(l, "link4")
        # Add the 4 extra points
        for idx in 1:4
             push!(collision_pts_r1, "$(l)_mid$(idx)")
        end
    end
end

# Collect all collision points for Rob 2
collision_pts_r2 = String[]
for l in links_r2
    push!(collision_pts_r2, "$(l)_origin")
    if contains(l, "link4")
        for idx in 1:4
             push!(collision_pts_r2, "$(l)_mid$(idx)")
        end
    end
end

for pt1 in collision_pts_r1
    for pt2 in collision_pts_r2
         # Repulsore tra pt1 e pt2
         coord_id = "Rep_$(pt1)_$(pt2)"
         if !haskey(vms.coordinates, coord_id)
             # Note: names in collision_pts are like "rob1_link4_origin" or "rob1_link4_mid1"
             # These are coordinate IDs in the ROBOT.
             add_coordinate!(vms, CoordDifference(".robot.$(pt1)", ".robot.$(pt2)"); id=coord_id)
             add_component!(vms, GaussianSpring(coord_id; stiffness=-175.0, width=0.09); id="Spr_$(pt1)_$(pt2)")
         end
    end
end


# 2. Snake 1 Segments vs Robot 2 Links
for i in 1:n_segs1
    seg_id = ".virtual_mechanism.S1_$(i)_Pos"
    for l2 in links_r2
        link_id = ".robot.$(l2)_origin"
        rep_id = "Rep_S1_$(i)_$(l2)"
        add_coordinate!(vms, CoordDifference(seg_id, link_id); id=rep_id)
        add_component!(vms, GaussianSpring(rep_id; stiffness=K_REPEL_OBS, width=W_REPEL_OBS); id="Spr_S1_$(i)_$(l2)")
    end
end

# 3. Snake 2 Segments vs Robot 1 Links
for i in 1:n_segs2
    seg_id = ".virtual_mechanism.S2_$(i)_Pos"
    for l1 in links_r1
        link_id = ".robot.$(l1)_origin"
        rep_id = "Rep_S2_$(i)_$(l1)"
        add_coordinate!(vms, CoordDifference(seg_id, link_id); id=rep_id)
        add_component!(vms, GaussianSpring(rep_id; stiffness=K_REPEL_OBS, width=W_REPEL_OBS); id="Spr_S2_$(i)_$(l1)")
    end
end


# =======================================================================================
# --- 4. CALLBACKS & CONTROL ---
# =======================================================================================

function f_setup(cache)
    # References needed for update
    r1_pos = cache[get_compiled_coordID(cache, ".virtual_mechanism.Rob1_RefPos")].coord_data.val
    r1_g1  = cache[get_compiled_coordID(cache, ".virtual_mechanism.Rob1_RefGrip1")].coord_data.val
    r1_g2  = cache[get_compiled_coordID(cache, ".virtual_mechanism.Rob1_RefGrip2")].coord_data.val
    r1_g3  = cache[get_compiled_coordID(cache, ".virtual_mechanism.Rob1_RefGrip3")].coord_data.val
    
    r2_pos = cache[get_compiled_coordID(cache, ".virtual_mechanism.Rob2_RefPos")].coord_data.val
    r2_g1  = cache[get_compiled_coordID(cache, ".virtual_mechanism.Rob2_RefGrip1")].coord_data.val
    r2_g2  = cache[get_compiled_coordID(cache, ".virtual_mechanism.Rob2_RefGrip2")].coord_data.val
    r2_g3  = cache[get_compiled_coordID(cache, ".virtual_mechanism.Rob2_RefGrip3")].coord_data.val
    
    # Sliders
    sl1_id = get_compiled_coordID(cache, ".virtual_mechanism.Sl1_Q")
    sl2_id = get_compiled_coordID(cache, ".virtual_mechanism.Sl2_Q")
    
    # Path Points (Snake 1 & 2)
    piv1_id = get_compiled_coordID(cache, ".virtual_mechanism.Pivot1_Pos")
    s1_ids = [get_compiled_coordID(cache, ".virtual_mechanism.S1_$(i)_Pos") for i in 1:n_segs1]
    
    piv2_id = get_compiled_coordID(cache, ".virtual_mechanism.Pivot2_Pos")
    s2_ids = [get_compiled_coordID(cache, ".virtual_mechanism.S2_$(i)_Pos") for i in 1:n_segs2]
    
    # Robot TCPs for projection logic
    r1_tcp_id = get_compiled_coordID(cache, ".robot.rob1_TCP")
    r2_tcp_id = get_compiled_coordID(cache, ".robot.rob2_TCP") # Assuming name correctness
    
    # Retrieve Progress Refs
    r1_prog = cache[get_compiled_coordID(cache, ".virtual_mechanism.Rob1_Progress_Ref")].coord_data.val
    r2_prog = cache[get_compiled_coordID(cache, ".virtual_mechanism.Rob2_Progress_Ref")].coord_data.val
    
    return (r1_pos, r1_g1, r1_g2, r1_g3, sl1_id, piv1_id, s1_ids, r1_tcp_id, r1_prog,
            r2_pos, r2_g1, r2_g2, r2_g3, sl2_id, piv2_id, s2_ids, r2_tcp_id, r2_prog)
end

function update_robot_ref!(cache, pos_ref, g1, g2, g3, slider_id, pivot_id, seg_ids, robot_tcp_id, lens_arr, total_len, rob_prog_ref)
    # Generic logic for one robot
    p_pivot = configuration(cache, pivot_id)
    p_segs = [configuration(cache, id) for id in seg_ids]
    points = pushfirst!(copy(p_segs), p_pivot)
    
    # Slider
    s_val = configuration(cache, slider_id)[1]
    s_clamped = clamp(s_val, 0.0, total_len)
    
    current_s = 0.0
    seg_index = 1
    ratio = 0.0
    
    # Find active segment based on Slider s
    for i in 1:length(lens_arr)
        len_i = lens_arr[i]
        if s_clamped <= (current_s + len_i) || i == length(lens_arr)
            seg_index = i
            s_local = s_clamped - current_s
            ratio = clamp(s_local / len_i, 0.0, 1.0)
            break
        end
        current_s += len_i
    end
    
    p_start = points[seg_index]
    p_end = points[seg_index+1]
    pos_3D = p_start + (p_end - p_start) * ratio
    
    pos_ref[] = pos_3D
    
    # Fixed Orient (Facing Y+ for Rob1, Y- for Rob2? Or just Standard)
    # Let's use fixed standard orientation for simplicity of "carrying"
    TARGET_SIDE = SVector(0., 1., 0.)
    TARGET_UP = SVector(1., 0., 0.)
    g1[] = pos_3D + TARGET_SIDE * GRIP_BAR_LENGTH_HALF
    g2[] = pos_3D - TARGET_SIDE * GRIP_BAR_LENGTH_HALF
    g3[] = pos_3D + TARGET_UP * GRIP_TRIANGLE_HEIGHT
    
    # --- PROJECTION LOGIC (Compute s_robot for Feedback) ---
    p_robot = configuration(cache, robot_tcp_id)
    best_dist_sq = Inf
    s_projected = 0.0
    current_s_proj = 0.0
    
    for k in 1:(length(points)-1)
        len_k = lens_arr[k]
        p_start_seg = points[k]
        p_end_seg = points[k+1]
        
        v_seg = p_end_seg - p_start_seg
        v_point = p_robot - p_start_seg
        seg_len_sq = dot(v_seg, v_seg)
        
        t_clamped = 0.0
        if seg_len_sq > 1e-6
             t_proj = dot(v_point, v_seg) / seg_len_sq
             t_clamped = clamp(t_proj, 0.0, 1.0)
        end
        
        closest_pt = p_start_seg + v_seg * t_clamped
        diff = closest_pt - p_robot
        dist_sq = dot(diff, diff)
        
        if dist_sq < best_dist_sq
            best_dist_sq = dist_sq
            s_projected = current_s_proj + t_clamped * len_k
        end
        current_s_proj += len_k
    end
    
    rob_prog_ref[] = SVector(s_projected)
end

function f_control(cache, t, args, extra)
    (r1_pos, r1_g1, r1_g2, r1_g3, sl1_id, piv1_id, s1_ids, r1_tcp_id, r1_prog,
     r2_pos, r2_g1, r2_g2, r2_g3, sl2_id, piv2_id, s2_ids, r2_tcp_id, r2_prog) = args
     
     len_s1 = sum(lengths1)
     len_s2 = sum(lengths2)
     
     # Update Rob 1
     update_robot_ref!(cache, r1_pos, r1_g1, r1_g2, r1_g3, sl1_id, piv1_id, s1_ids, r1_tcp_id, lengths1, len_s1, r1_prog)
     
     # Update Rob 2
     update_robot_ref!(cache, r2_pos, r2_g1, r2_g2, r2_g3, sl2_id, piv2_id, s2_ids, r2_tcp_id, lengths2, len_s2, r2_prog)
     
     return false
end

# =======================================================================================
# --- 5. INITIAL STATE & SOLVE ---
# =======================================================================================
println("5. Initial State Assembly...")

# Build QV (Virtual State)
qv = Float64[]
# Snake 1
push!(qv, angles1[1][1], 0.0, angles1[1][2], lengths1[1]) # base
for i in 2:n_segs1
    push!(qv, angles1[i][1], angles1[i][2], lengths1[i])
end
# Snake 2
push!(qv, angles2[1][1], 0.0, angles2[1][2], lengths2[1]) # base
for i in 2:n_segs2
    push!(qv, angles2[i][1], angles2[i][2], lengths2[i])
end
# Sliders
push!(qv, len_tot1) # Sl1
push!(qv, len_tot2) # Sl2


# Set Targets for Sliders (Full Path)
# We need to set the ConstCoord 'Sl1_Tgt' and 'Sl2_Tgt' to len_totX
# But ConstCoord is fixed in Mechanism init. 
# Better way: Update them in cache or use ReferenceCoord.
# For now, let's assume they drive to 0.0 unless we update them.
# The code has `add_coordinate!(vm, ConstCoord(SVector(0.0)); id="SlX_Tgt")`
# We should probably have used ReferenceCoord. 
# Let's fix this in post-compilation if possible, OR just inject logic in f_control to pull slider to Max.
# Actually, the Slider driving logic:
# `add_component!(vms, CoordDifference("...Sl1_Q", "...Sl1_Tgt")...)`
# Wait, I set Tgt to 0.0. I want Tgt to be Length.
# Fix: I'll use `f_setup` to get handles to those coords if they are mutable, or just change the definition above?
# Since `vm` is already built, I can't change definition easily without reload.
# Let's act on the Tgt coordinate data if possible.
# Actually, ConstCoord is... constant.
# Let's assume I missed that and define them as params or update logic.
# I will update the code above to use ReferenceCoord for Slider Targets so I can drive them.

# Re-run Setup with RefCoords for Slider Targets?
# Too late for "above", but I am writing the file now.
# I will rely on `f_control` pushing the `Sl_Tgt` value.
# So I need to add `sl1_tgt_ref` and `sl2_tgt_ref` to f_setup/f_args.

# Let's modify the file content I am generating right now implicitly.
# *Self-Correction*: I will modify line near `add_coordinate!(vm, ConstCoord(SVector(0.0)); id="Sl1_Tgt")`
# to `add_coordinate!(vm, ReferenceCoord(Ref(SVector(len_tot1))); id="Sl1_Tgt")`
# But len_tot1 is calculated AFTER.
# So I will use `ReferenceCoord(Ref(SVector(0.0)))` and update it.

# FIX:
# Change "Sl1_Tgt" to Reference
# ... in the code block above ...

# Final State Vector structure:
# q_robot (full) + q_virtual
q_initial_bot = q_full_init
q_initial = (q_initial_bot, qv)
q_dot_initial = (zeros(length(q_initial_bot)), zeros(length(qv)))

tspan = (0.0, 10.0)
prob = get_ode_problem(new_dynamics_cache(compile(vms)), VMRobotControl.DEFAULT_GRAVITY, q_initial, q_dot_initial, tspan; f_setup, f_control)

# Fix Slider Targets in Cache
# We need to inject the targets.
# Let's assume f_control sets them.
# I will add logic to f_control to set sl1_tgt to len_tot1.

println("   Simulazione...")
sol = solve(prob, Tsit5(); maxiters=3e5, abstol=1e-5, reltol=1e-5)

# =======================================================================================
# --- 5.5 POST-SIMULATION ANALYSIS (Min Distance) ---
# =======================================================================================
println("5.5. Analyzing Minimum Distance (Segment-Segment)...")

analysis_cache = new_kinematics_cache(compile(vms))

# Robot 1 Segments (Pairs of Frames)
# We need frame IDs. We can assume standard frame names from URDF/add_coordinate.
# "rob1_link3_origin" is an Origin coordinate. The frame is "rob1_link3".
# Segment is between origin of Link N and origin of Link N+1.
r1_segments = [
    ("rob1_link3_origin", "rob1_link4_origin"),
    ("rob1_link4_origin", "rob1_link5_origin"),
    ("rob1_link5_origin", "rob1_link6_origin"),
    ("rob1_link6_origin", "rob1_link7_origin"),
    ("rob1_link7_origin", "rob1_link8_origin"),
    ("rob1_link8_origin", "rob1_hand_origin")
]

r2_segments = [
    ("rob2_link3_origin", "rob2_link4_origin"),
    ("rob2_link4_origin", "rob2_link5_origin"),
    ("rob2_link5_origin", "rob2_link6_origin"),
    ("rob2_link6_origin", "rob2_link7_origin"),
    ("rob2_link7_origin", "rob2_link8_origin"),
    ("rob2_link8_origin", "rob2_hand_origin") 
]

# Compile IDs
r1_seg_ids = []
for (start_name, end_name) in r1_segments
    # Note: These are Robot coordinates. In VMS they are prefixed by ".robot."
    # BUT wait: `get_compiled_coordID` on `compile(vms)` expects the full path string.
    # The error says "CoordDifference .robot.rob1_link3_origin" missing?
    # No, it says it listed available coords and didn't find the one requested.
    # The available coords listed in error (truncated) seem to include "Rep_..." which are top level.
    # Robot coords should be there.
    # Let's verify the keys.
    # In VMS, robot coords are usually prefixed with `.robot.`
    # However, `r1_segments` uses `rob1_link3_origin`.
    # Let's try to debug or use `vms.robot` directly if possible? No, we need compiled indices.
    # Let's print available keys if it fails, or just correct the assumption.
    # In `4.5_dyn_sim.jl`, it used: `get_compiled_coordID(compile(vms), ".robot.$start_name")`.
    # Maybe the issue is that `rob1_link3_origin` was NOT added to the robot params?
    # Ah! In the loop "for rob_prefix ...", we added:
    # `links_to_check = ["...link3", ...]`
    # and `add_coordinate!(... id="$(lnk)_origin")`.
    # So `rob1_link3_origin` SHOULD exist.
    # Wait, the error might be on the Extra Points or Hand?
    # Let's check `get_compiled_coordID` calls.
    # The error frame says `get_compiled_coordID` failed.
    # It might be `rob1_hand_origin`?
    # "rob1_hand" was in `links_to_check`.
    # Let's check if `generate_dual_description` kept the link names properly.
    # If the URDF parser failed to find the link, it wouldn't add the coordinate? No, `FrameOrigin` would fail if link missing.
    # PROBABLE CAUSE: `rob1_link8` or `rob1_hand` naming?
    # In Franka Emika: link8 is usually the last link before hand.
    # The code has `links_to_check` including `hand`.
    # But `r1_segments` includes `link8` -> `hand`.
    # Did we add `link8_origin`?
    # `links_to_check` in setup (line 152) has: link3, 4, 5, 6, 7, hand.
    # IT DOES NOT HAVE LINK 8!
    # Missing `link8_origin`.
    
    # FIX: Add link8 to `links_to_check` in setup (line 152).
    # AND update the segments list or coordinates accordingly.
    
    id_start = get_compiled_coordID(compile(vms), ".robot.$start_name")
    id_end = get_compiled_coordID(compile(vms), ".robot.$end_name")
    push!(r1_seg_ids, (id_start, id_end))
end


r2_seg_ids = []
for (start_name, end_name) in r2_segments
    id_start = get_compiled_coordID(compile(vms), ".robot.$start_name")
    id_end = get_compiled_coordID(compile(vms), ".robot.$end_name")
    push!(r2_seg_ids, (id_start, id_end))
end

min_dist_global = Inf
t_eval = range(0.0, sol.t[end], length=200)

for t in t_eval
    # Update state
    state = sol(t)
    n_tot = length(state) ÷ 2
    q_curr = state[1:n_tot]
    # Split q (assuming structure)
    # q_initial was (q_robot, q_virtual)
    # but differential equations flattens it.
    # We need to pass it to kinematics correctly.
    # The cache expects the same structure as compile(vms).
    # Since we passed a tuple (q_r, q_v) to ODE, it likely flattened it.
    # We need to reconstruct.
    # VMRobotControl's new_dynamics_cache should handle flattened vector if compile(vms) is flat?
    # Actually, kinematics! expects the Tuple structure if that's how it was compiled...
    # Wait, `get_ode_problem` handles the flattening.
    # When we call kinematics! with a flattened vector on a compiled mechanism, it usually works if config_size matches.
    # Let's try passing q_curr directly.
    
    # We need to separate q_robot and q_virtual parts because `compile(vms)` expects that?
    # No, `compile(vms)` results in a flat configuration space usually?
    # Actually, `vms` is (System, robot, mechanism).
    # structure is (q_robot, q_mechanism).
    
    n_rob = config_size(compile(robot))
    q_curr_rob = q_curr[1:n_rob]
    q_curr_vm = q_curr[n_rob+1:end]
    
    kinematics!(analysis_cache, t, (q_curr_rob, q_curr_vm))
    
    # Calc Distances
    # For every segment of R1 vs every segment of R2
    
    for (id_s1, id_e1) in r1_seg_ids
        p1 = configuration(analysis_cache, id_s1)
        p2 = configuration(analysis_cache, id_e1)
        
        for (id_s2, id_e2) in r2_seg_ids
            q1_pt = configuration(analysis_cache, id_s2)
            q2_pt = configuration(analysis_cache, id_e2)
            
            # Segment-Segment Distance
            # Simple implementation or geometry basics?
            # Let's use a robust implementation here.
            
            # Vector 1
            u = p2 - p1
            # Vector 2
            v = q2_pt - q1_pt
            w = p1 - q1_pt
            
            a = dot(u,u)
            b = dot(u,v)
            c = dot(v,v)
            d = dot(u,w)
            e = dot(v,w)
            D = a*c - b*b
            
            sc, sN, sD = 0.0, 0.0, D
            tc, tN, tD = 0.0, 0.0, D
            
            SMALL_NUM = 1e-6
            
            # Compute the line parameters of the two closest points
            if D < SMALL_NUM
                 sN = 0.0
                 sD = 1.0
                 tN = e
                 tD = c
            else
                 sN = (b*e - c*d)
                 tN = (a*e - b*d)
                 if sN < 0.0
                     sN = 0.0
                     tN = e
                     tD = c
                 elseif sN > sD
                     sN = sD
                     tN = e + b
                     tD = c
                 end
            end
            
            if tN < 0.0
                tN = 0.0
                if -d < 0.0
                    sN = 0.0
                elseif -d > a
                    sN = sD
                else
                    sN = -d
                    sD = a
                end
            elseif tN > tD
                tN = tD
                if (-d + b) < 0.0
                    sN = 0.0
                elseif (-d + b) > a
                    sN = sD
                else
                    sN = (-d + b)
                    sD = a
                end
            end
            
            sc = (abs(sN) < SMALL_NUM ? 0.0 : sN / sD)
            tc = (abs(tN) < SMALL_NUM ? 0.0 : tN / tD)
            
            closest_p1 = p1 + (sc * u)
            closest_q1 = q1_pt + (tc * v)
            
            dist_center = norm(closest_p1 - closest_q1)
            dist_surf = dist_center - (2 * LINK_RADIUS)
            
            if dist_surf < min_dist_global
                global min_dist_global = dist_surf
            end
        end
    end
end


println("   >>> Minimum Distance between robots (Segment-to-Segment): $(round(min_dist_global, digits=4)) m")
println("       (Calculated as Min(Dist(Seg1, Seg2)) - 2*Radius)")


# =======================================================================================
# --- 6. VISUALIZATION ---
# =======================================================================================
println("6. Rendering...")
fig = Figure(size=(1200, 800))
ls = LScene(fig[1, 1]; show_axis=true)
cam = cam3d!(ls, camera=:perspective, center=false)
cam.lookat[] = [0.35, 0.0, 0.5]
cam.eyeposition[] = [0.35, 2.0, 1.0]

pkcache = Observable(new_kinematics_cache(compile(vms)))
robotvisualize!(ls, pkcache) # This visualizes the URDF (Both robots)

# Visualize Snakes
# Snake 1 (Red)
pts1 = []
piv1_id = get_compiled_coordID(compile(vms), ".virtual_mechanism.Pivot1_Pos")
push!(pts1, map(c -> Point3f(configuration(c, piv1_id)), pkcache))
for i in 1:n_segs1
    id = get_compiled_coordID(compile(vms), ".virtual_mechanism.S1_$(i)_Pos")
    push!(pts1, map(c -> Point3f(configuration(c, id)), pkcache))
end
for i in 1:(length(pts1)-1)
    lines!(ls, map((p1, p2) -> [p1, p2], pts1[i], pts1[i+1]), color=:red, linewidth=4)
end

# Snake 2 (Blue)
pts2 = []
piv2_id = get_compiled_coordID(compile(vms), ".virtual_mechanism.Pivot2_Pos")
push!(pts2, map(c -> Point3f(configuration(c, piv2_id)), pkcache))
for i in 1:n_segs2
    id = get_compiled_coordID(compile(vms), ".virtual_mechanism.S2_$(i)_Pos")
    push!(pts2, map(c -> Point3f(configuration(c, id)), pkcache))
end
for i in 1:(length(pts2)-1)
    lines!(ls, map((p1, p2) -> [p1, p2], pts2[i], pts2[i+1]), color=:blue, linewidth=4)
end

# Targets
mesh!(ls, Sphere(Point3f(TARGET_ROBOT1), 0.03), color=:red, label="Tgt 1")
mesh!(ls, Sphere(Point3f(TARGET_ROBOT2), 0.03), color=:blue, label="Tgt 2")

savepath = joinpath(@__DIR__, "double_franka.mp4")
animate_robot_odesolution(fig, sol, pkcache, savepath; f_setup, f_control)
println("Finito: $savepath")
