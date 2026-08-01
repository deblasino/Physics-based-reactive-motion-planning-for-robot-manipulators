# =======================================================================================
# SIMULAZIONE VMC IBRIDA CONTINUA - HEADLESS (FIXED ROUND & JOINPATH)
# =======================================================================================

using DifferentialEquations
using LinearAlgebra
using StaticArrays
using VMRobotControl
using FileIO, UUIDs
using Random

# Disabilita output grafico se presente qualche residuo
ENV["GKSwstype"] = "100"

try
    FileIO.add_format(format"DAE", (), ".dae", [:DigitalAssetExchangeFormatIO => UUID("43182933-f65b-495a-9e05-4d939cea427d")])
catch
end

# =======================================================================================
# --- CONFIGURAZIONE LOGGING ---
# =======================================================================================
const RESULTS_FILENAME = "vmc_continuous_results_2.txt"
const DATA_LOG_FILENAME = "simulation_db_static.txt"

# Inizializza file risultati se non esiste
if !isfile(RESULTS_FILENAME)
    open(RESULTS_FILENAME, "w") do f
        write(f, "Sim_ID\tSuccess\tPlan_Time_s\tExec_Time_s\tMin_Safe_Dist_m\tN_Segments\tPath_Length_m\n")
    end
end

# =======================================================================================
# --- PARAMETRI FISICI COSTANTI ---
# =======================================================================================
const GRIP_BAR_LENGTH_HALF = 0.20
const GRIP_TRIANGLE_HEIGHT = 0.20

# Parametri Snake
const MAX_SEGMENTS = 10         
const L_SEGMENT_DEFAULT = 0.15  
const ARRIVAL_THRESHOLD = L_SEGMENT_DEFAULT 
const K_TELESCOPIC = 80.0       
const D_TELESCOPIC = 5.0        
const K_ATTR_TARGET = 80.0      
const K_REPEL_OBS = -70.0       
const W_REPEL_OBS = 0.1
const SEG_MASS = 0.5
const SEG_INERTIA_VAL = (1/12) * SEG_MASS * L_SEGMENT_DEFAULT^2
const SEG_INERTIA_TENSOR = SMatrix{3,3}(SEG_INERTIA_VAL, 0, 0, 0, 1e-4, 0, 0, 0, SEG_INERTIA_VAL)

const WORKSPACE_MIN = SVector(-0.1, -1.2, 0.0)
const WORKSPACE_MAX = SVector(1.2, 1.2, 1.5)
const OBS_RADIUS = 0.04
const LINK_RADIUS = 0.05
const NUM_OBSTACLES = 20

# Percorso URDF corretto
const PKG_ROOT = dirname(dirname(pathof(VMRobotControl)))
const URDF_PATH = joinpath(PKG_ROOT, "URDFs/franka_description/urdfs/fr3_franka_hand(copy).urdf")

# =======================================================================================
# --- LOOP DI SIMULAZIONE CONTINUA ---
# =======================================================================================
global simulation_counter = 0

println("=== AVVIO SIMULAZIONE CONTINUA ===")
println("URDF Path: $URDF_PATH")
println("Output file: $RESULTS_FILENAME")
println("Database file: $DATA_LOG_FILENAME")

while true
    global simulation_counter += 1
    try
        println("\n-------------------------------------------------------------")
        println(">>> AVVIO SIMULAZIONE #$simulation_counter")
        
        # ---------------------------------------------------------
        # 1. SETUP AMBIENTE RANDOMIZZATO
        # ---------------------------------------------------------
        Random.seed!(simulation_counter) # Seed diverso per ogni iterazione
        
        # Randomizzazione Posizione
        # X: 0.5 - 0.7
        # Y: +/- (0.4 - 0.6)
        # Z: 0.1 - 0.8
        
        x_pivot = 0.5 + rand() * 0.2
        x_ee    = 0.5 + rand() * 0.2
        
        y_pivot = -(0.4 + rand() * 0.2) # Mantengo segno negativo originale
        y_ee    = 0.4 + rand() * 0.2    # Mantengo segno positivo originale

        z_pivot = 0.1 + rand() * 0.7
        z_ee    = 0.1 + rand() * 0.7
        
        current_pivot_point = SVector(x_pivot, y_pivot, z_pivot)
        current_ee_initial  = SVector(x_ee, y_ee, z_ee)
        
        println("   Pivot Point: $(round.(current_pivot_point, digits=3))")
        println("   EE Initial : $(round.(current_ee_initial, digits=3))")

        # Generazione Ostacoli
        current_obstacles = SVector{3, Float64}[]
        current_obstacles_data = [] # Per compatibilità database: (pos, dir, amp, freq)
        
        for _ in 1:NUM_OBSTACLES
            pos = SVector(
                WORKSPACE_MIN[1] + rand() * (WORKSPACE_MAX[1] - WORKSPACE_MIN[1]),
                WORKSPACE_MIN[2] + rand() * (WORKSPACE_MAX[2] - WORKSPACE_MIN[2]),
                WORKSPACE_MIN[3] + rand() * (WORKSPACE_MAX[3] - WORKSPACE_MIN[3])
            )
            push!(current_obstacles, pos)
            # Dati fittizi per ostacoli statici (vel=0, amp=0, freq=0)
            push!(current_obstacles_data, (pos, SVector(0.,0.,0.), 0.0, 0.0))
        end
        
        # ---------------------------------------------------------
        # 2. SETUP ROBOT & IK (Initial State)
        # ---------------------------------------------------------
        cfg = URDFParserConfig(; suppress_warnings=true)
        if !isfile(URDF_PATH)
            error("File URDF non trovato: $URDF_PATH")
        end
        robot = parseURDF(URDF_PATH, cfg)
        add_gravity_compensation!(robot, VMRobotControl.DEFAULT_GRAVITY)

        # Setup Safety Springs
        joint_limits = cfg.joint_limits
        for (i, τ_coulomb) in zip(1:7, [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
            joint_name = "fr3_joint$i"
            coord_id = "J$i"
            add_coordinate!(robot, JointSubspace(joint_name); id=coord_id)
            limits = joint_limits[joint_name]
            if !isnothing(limits) && !isnothing(limits.lower) && !isnothing(limits.upper)
                add_deadzone_springs!(robot, 50.0, (limits.lower + 0.1, limits.upper - 0.1), coord_id)
            end
            add_component!(robot, TanhDamper(τ_coulomb, 1e-1, coord_id); id="JointDamper$i")
        end

        add_coordinate!(robot, FramePoint("fr3_hand_tcp", SVector(0.0, GRIP_BAR_LENGTH_HALF, 0.0)); id="P_grip_1")
        add_coordinate!(robot, FramePoint("fr3_hand_tcp", SVector(0.0, -GRIP_BAR_LENGTH_HALF, 0.0)); id="P_grip_2")
        add_coordinate!(robot, FramePoint("fr3_hand_tcp", SVector(GRIP_TRIANGLE_HEIGHT, 0.0, 0.0)); id="P_grip_3")
        add_coordinate!(robot, FrameOrigin("fr3_hand_tcp"); id="TCP")

        # Posizionamento Robot (IK)
        ik_target_id = "IK_Target"
        ik_err_id = "IK_Error"
        add_coordinate!(robot, ConstCoord(current_ee_initial); id=ik_target_id)
        add_coordinate!(robot, CoordDifference("TCP", ik_target_id); id=ik_err_id)
        add_component!(robot, LinearSpring(2000.0, ik_err_id); id="IK_Spring")
        add_component!(robot, LinearDamper(100.0, ik_err_id); id="IK_Damper")

        m_ik = compile(robot)
        n_dof_rob = config_size(m_ik)
        q_ik_guess = zeros(n_dof_rob)
        if n_dof_rob >= 7
            q_ik_guess[1:7] = [π/2, -π/4, 0.0, -3*π/4, 0.0, π, π/4]
        end
        
        # Solve IK veloce
        prob_ik = get_ode_problem(new_dynamics_cache(m_ik), VMRobotControl.DEFAULT_GRAVITY, q_ik_guess, zeros(n_dof_rob), (0.0, 1.5))
        sol_ik = solve(prob_ik, Tsit5(); abstol=1e-4, reltol=1e-4)
        q_robot_full_start = sol_ik.u[end][1:n_dof_rob]

        # Cleanup IK components
        delete!(robot.components, "IK_Spring")
        delete!(robot.components, "IK_Damper")
        delete!(robot.coordinates, ik_err_id)
        delete!(robot.coordinates, ik_target_id)
        
        # ---------------------------------------------------------
        # 2.5 CHECK COLLISIONI INIZIALI
        # ---------------------------------------------------------
        # Aggiungiamo coordinate per i link per fare il check
        # Usiamo gli stessi nomi che verranno usati dopo per evitare duplicati o errori
        check_links = ["fr3_link4", "fr3_link5", "fr3_link6", "fr3_link7", "fr3_link8", "fr3_hand"]
        check_link_segments = [
            ("fr3_link4", "fr3_link5"),
            ("fr3_link5", "fr3_link6"),
            ("fr3_link6", "fr3_link7"),
            ("fr3_link7", "fr3_link8"),
            ("fr3_link8", "fr3_hand")
        ]
        
        for lnk in check_links
            id_coord = "$(lnk)_origin"
            # Aggiungiamo solo se non esiste (anche se qui dovrebbe essere pulito, è più sicuro)
            if !haskey(robot.coordinates, id_coord)
                add_coordinate!(robot, FrameOrigin(lnk); id=id_coord)
            end
        end
        
        m_check = compile(robot)
        k_check = new_kinematics_cache(m_check)
        # FIX: kinematics! signature is (cache, t, q)
        kinematics!(k_check, 0.0, q_robot_full_start) 
        
        initial_collision = false
        min_dist_check = Inf
        
        for (start_lnk, end_lnk) in check_link_segments
            id_start = get_compiled_coordID(m_check, "$(start_lnk)_origin")
            id_end   = get_compiled_coordID(m_check, "$(end_lnk)_origin")
            
            p_start = configuration(k_check, id_start)
            p_end   = configuration(k_check, id_end)
            
            v_seg = p_end - p_start
            seg_len_sq = dot(v_seg, v_seg)
            
            for obs_pos in current_obstacles
                if seg_len_sq > 1e-6
                    t_proj = dot(obs_pos - p_start, v_seg) / seg_len_sq
                    t_clamped = clamp(t_proj, 0.0, 1.0)
                    closest_pt = p_start + v_seg * t_clamped
                else
                    closest_pt = p_start
                end
                
                dist_surf = norm(obs_pos - closest_pt) - (LINK_RADIUS + OBS_RADIUS)
                if dist_surf < 0.0
                    initial_collision = true
                end
                if dist_surf < min_dist_check
                    min_dist_check = dist_surf
                end
            end
        end
        
        if initial_collision
            println("   [SKIP] Collisione iniziale rilevata! (Min Dist: $(round(min_dist_check, digits=4)))")
            open(DATA_LOG_FILENAME, "a") do f
                write(f, "RESULT: FAIL\n")
                write(f, "FAIL_TYPE: INITIAL_COLLISION\n")
                write(f, "Sim_ID: $simulation_counter\n")
                write(f, "Reason: Initial Collision Detected\n")
                write(f, "--------------------------------------------------\n")
            end
            continue
        end

        # ---------------------------------------------------------
        # 3. PATH PLANNING (SNAKE GENERATOR)
        # ---------------------------------------------------------
        t_plan_start = Base.time()
        
        vm_gen = Mechanism{Float64}("SnakeGenerator")
        gen_pivot = add_frame!(vm_gen, "gen_pivot")
        gen_ry = add_frame!(vm_gen, "gen_ry")

        add_joint!(vm_gen, Rigid(Transform(current_pivot_point)); parent=root_frame(vm_gen), child=gen_pivot, id="Gen_Pivot_Joint")
        add_joint!(vm_gen, Revolute(SVector(0., 0., 1.)); parent=gen_pivot, child=gen_ry, id="Gen_Base_Yaw")
        add_coordinate!(vm_gen, FrameOrigin(gen_pivot); id="gen_pivot")
        add_coordinate!(vm_gen, ConstCoord(current_ee_initial); id="Gen_Target")

        # Variabili Loop Generazione
        prev_frame = gen_ry
        q_prev = Float64[] 
        gen_results_lengths = Float64[]
        gen_results_angles = Tuple{Float64, Float64}[]
        num_generated_segments = 0
        current_tip_pos = current_pivot_point
        reached_target = false
        
        while !reached_target && num_generated_segments < MAX_SEGMENTS
            num_generated_segments += 1
            i = num_generated_segments
            
            # Build Segment
            joint_frame = add_frame!(vm_gen, "gen_j$(i)")
            s_frame = add_frame!(vm_gen, "gen_seg$(i)")
            parent_j = (i == 1) ? prev_frame : add_frame!(vm_gen, "gen_int$(i)")
            
            if i > 1
                add_joint!(vm_gen, Revolute(SVector(0., 0., 1.)); parent=prev_frame, child=parent_j, id="Gen_J$(i)_Yaw")
            end
            add_joint!(vm_gen, Revolute(SVector(1., 0., 0.)); parent=parent_j, child=joint_frame, id="Gen_J$(i)_Pitch")
            
            prism_id = "Gen_Prism$(i)"
            add_joint!(vm_gen, Prismatic(SVector(0.0, 0.0, 1.0)); parent=joint_frame, child=s_frame, id=prism_id) 
            
            # Physics components
            prism_coord_id = "Gen_Len_Phys_Coord$(i)"
            add_coordinate!(vm_gen, JointSubspace(prism_id); id=prism_coord_id)
            add_component!(vm_gen, LinearInerter(SEG_MASS, prism_coord_id); id="Gen_Len_Inertia$(i)") 
            add_component!(vm_gen, LinearDamper(D_TELESCOPIC * 2.0, prism_coord_id); id="Gen_Len_Phys_Damp$(i)")
            add_coordinate!(vm_gen, ConstCoord(SVector(L_SEGMENT_DEFAULT)); id="Gen_Nominal_Len$(i)")
            add_coordinate!(vm_gen, CoordDifference(prism_coord_id, "Gen_Nominal_Len$(i)"); id="Gen_Len_Err$(i)")
            add_component!(vm_gen, LinearSpring(K_TELESCOPIC, "Gen_Len_Err$(i)"); id="Gen_Len_Spring$(i)")
            
            add_coordinate!(vm_gen, FrameAngularVelocity(joint_frame); id="Gen_Vel$(i)")
            add_component!(vm_gen, Inertia(SEG_INERTIA_TENSOR, "Gen_Vel$(i)"); id="Gen_Inertia$(i)")
            add_component!(vm_gen, LinearDamper(0.1 * I(3), "Gen_Vel$(i)"); id="Gen_RotDamp$(i)")
            add_coordinate!(vm_gen, FrameOrigin(s_frame); id="Gen_Pos$(i)")

            # Repulsione Ostacoli
            for (k, obs) in enumerate(current_obstacles)
                obs_name = "Gen_Obs$(i)_$(k)"
                if !haskey(vm_gen.coordinates, obs_name)
                    add_coordinate!(vm_gen, ConstCoord(obs); id=obs_name)
                end
                add_coordinate!(vm_gen, CoordDifference("Gen_Pos$(i)", obs_name); id="Gen_RepelErr$(i)_$(k)")
                add_component!(vm_gen, GaussianSpring("Gen_RepelErr$(i)_$(k)"; stiffness=K_REPEL_OBS, width=W_REPEL_OBS); id="Gen_Repel$(i)_$(k)")
            end

            # Attrazione
            if i > 1 && haskey(vm_gen.components, "Gen_Attract$(i-1)")
                delete!(vm_gen.components, "Gen_Attract$(i-1)")
            end
            add_coordinate!(vm_gen, CoordDifference("Gen_Pos$(i)", "Gen_Target"); id="Gen_AttrErr$(i)")
            add_component!(vm_gen, LinearSpring(K_ATTR_TARGET, "Gen_AttrErr$(i)"); id="Gen_Attract$(i)")
            
            prev_frame = s_frame
            
            # Solve Segment
            m_step = compile(vm_gen)
            q_start_seg = (i == 1) ? [0.0, 0.0, L_SEGMENT_DEFAULT] : [q_prev; 0.0; 0.0; L_SEGMENT_DEFAULT]
            
            prob_seg = get_ode_problem(new_dynamics_cache(m_step), VMRobotControl.DEFAULT_GRAVITY, q_start_seg, zero_q̇(m_step), (0.0, 5.0))
            sol_seg = solve(prob_seg, Tsit5(); abstol=1e-4, reltol=1e-4)
            q_prev = sol_seg.u[end][1:config_size(m_step)]
            
            # Check dist
            k_check = new_kinematics_cache(m_step)
            kinematics!(k_check, 0.0, q_prev)
            tip_id_compiled = get_compiled_coordID(m_step, "Gen_Pos$(i)")
            current_tip_pos = configuration(k_check, tip_id_compiled)
            dist_after_solve = norm(current_ee_initial - current_tip_pos)
            current_len = q_prev[end]
            
            if dist_after_solve <= ARRIVAL_THRESHOLD && current_len <= (L_SEGMENT_DEFAULT * 1.3)
                reached_target = true
            end
        end
        
        t_planning = Base.time() - t_plan_start
        
        # Se fallisce generazione, log e continua
        if !reached_target
            println("   [FAIL] Planning fallito. Max segmenti raggiunti senza target.")
            open(RESULTS_FILENAME, "a") do f
                write(f, "$simulation_counter\tNO\t$t_planning\tNaN\tNaN\t$num_generated_segments\tNaN\n")
            end
            # Log Fallimento Planning
            open(DATA_LOG_FILENAME, "a") do f
                write(f, "RESULT: FAIL\n")
                write(f, "FAIL_TYPE: PLANNING\n")
                write(f, "Sim_ID: $simulation_counter\n")
                write(f, "Pivot: $current_pivot_point\n")
                write(f, "EE_Initial: $current_ee_initial\n")
                write(f, "Obstacles_Data: $current_obstacles_data\n")
                write(f, "Reason: Planning Failed\n")
                write(f, "--------------------------------------------------\n")
            end
            continue
        end

        # Estrazione Risultati Path
        idx = 1
        push!(gen_results_angles, (q_prev[idx], q_prev[idx+1]))
        push!(gen_results_lengths, q_prev[idx+2])
        idx += 3
        for i in 2:num_generated_segments
            push!(gen_results_angles, (q_prev[idx], q_prev[idx+1]))
            push!(gen_results_lengths, q_prev[idx+2])
            idx += 3
        end
        bar_length_total = sum(gen_results_lengths)
        
        println("   Planning OK: $num_generated_segments segmenti in $(round(t_planning, digits=3))s")

        # ---------------------------------------------------------
        # 4. ASSEMBLAGGIO VMS & SIMULAZIONE ROBOT
        # ---------------------------------------------------------
        vm = Mechanism{Float64}("VirtualSnake")
        pivot_frame = add_frame!(vm, "pivot_frame")
        frame_rz = add_frame!(vm, "frame_rz")
        frame_ry = add_frame!(vm, "frame_ry") 
        add_joint!(vm, Rigid(Transform(current_pivot_point)); parent=root_frame(vm), child=pivot_frame, id="PivotAnchor") 
        add_joint!(vm, Revolute(SVector(0., 0., 1.)); parent=pivot_frame, child=frame_rz, id="J_base_yaw")
        add_joint!(vm, Revolute(SVector(0., 1., 0.)); parent=frame_rz, child=frame_ry, id="J_base_pitch")
        add_coordinate!(vm, FrameOrigin(pivot_frame); id="Pivot_Pos")

        previous_frame = frame_ry
        for i in 1:num_generated_segments
            j_frame = add_frame!(vm, "joint$(i)_frame")
            s_frame = add_frame!(vm, "seg$(i)_frame")
            prism_id = "J_seg$(i)_length"
            
            if i == 1
                add_joint!(vm, Revolute(SVector(1., 0., 0.)); parent=previous_frame, child=j_frame, id="J_roll_base")
            else
                int_frame = add_frame!(vm, "int_frame_$(i)")
                add_joint!(vm, Revolute(SVector(0., 0., 1.)); parent=previous_frame, child=int_frame, id="J_seg$(i)_yaw")
                add_joint!(vm, Revolute(SVector(1., 0., 0.)); parent=int_frame, child=j_frame, id="J_seg$(i)_pitch")
            end
            add_joint!(vm, Prismatic(SVector(0.0, 0.0, 1.0)); parent=j_frame, child=s_frame, id=prism_id)
            
            add_coordinate!(vm, FrameAngularVelocity(s_frame); id="Seg$(i)_AngVel") 
            add_component!(vm, Inertia(SEG_INERTIA_TENSOR, "Seg$(i)_AngVel"); id="Seg$(i)_Inertia")
            add_component!(vm, LinearDamper(0.1 * I(3), "Seg$(i)_AngVel"); id="Seg$(i)_RotDamper")
            
            phys_coord_id = "Seg$(i)_Len_Phys_Coord"
            add_coordinate!(vm, JointSubspace(prism_id); id=phys_coord_id)
            add_component!(vm, LinearInerter(0.5, phys_coord_id); id="Seg$(i)_Len_Phys_Inertia")
            add_component!(vm, LinearDamper(D_TELESCOPIC * 2.0, phys_coord_id); id="Seg$(i)_Len_Phys_Damp")
            add_coordinate!(vm, JointSubspace(prism_id); id="Seg$(i)_Len_Q")
            add_coordinate!(vm, ConstCoord(SVector(L_SEGMENT_DEFAULT)); id="Seg$(i)_Nominal_Len")
            add_coordinate!(vm, FrameOrigin(s_frame); id="Seg$(i)_Pos")
            previous_frame = s_frame
        end

        # Slider
        slider_s_frame = add_frame!(vm, "slider_s_frame")
        add_joint!(vm, Prismatic(SVector(1., 0., 0.)); parent=root_frame(vm), child=slider_s_frame, id="J_slider_progress")
        add_coordinate!(vm, JointSubspace("J_slider_progress"); id="SliderCoord_s")
        add_component!(vm, LinearInerter(0.1, "SliderCoord_s"); id="SliderProgressInertance")

        add_coordinate!(vm, ReferenceCoord(Ref(current_ee_initial)); id="SliderWorldPos_Ref")
        add_coordinate!(vm, ReferenceCoord(Ref(current_ee_initial)); id="P_target_1_ref")
        add_coordinate!(vm, ReferenceCoord(Ref(current_ee_initial)); id="P_target_2_ref") 
        add_coordinate!(vm, ReferenceCoord(Ref(current_ee_initial)); id="P_target_3_ref")

        vms = VirtualMechanismSystem("SlidingControl", robot, vm)

        # Componenti VMS
        for i in 1:num_generated_segments
            add_coordinate!(vms, CoordDifference(".virtual_mechanism.Seg$(i)_Len_Q", ".virtual_mechanism.Seg$(i)_Nominal_Len"); id="Seg$(i)_Len_Err")
            add_component!(vms, LinearSpring(K_TELESCOPIC, "Seg$(i)_Len_Err"); id="Seg$(i)_Len_Spring")
            add_component!(vms, LinearDamper(D_TELESCOPIC, "Seg$(i)_Len_Err"); id="Seg$(i)_Len_Damper")
        end
        for (k, obs) in enumerate(current_obstacles)
            obs_name = "ObstaclePosition$(k)"
            add_coordinate!(vm, ConstCoord(obs); id=obs_name)
            for i in 1:num_generated_segments
                seg_pos_id = "Seg$(i)_Pos"
                err_id = "Seg$(i)_Err$(k)"
                add_coordinate!(vms, CoordDifference(".virtual_mechanism.$(seg_pos_id)", ".virtual_mechanism.$(obs_name)"); id=err_id)
                add_component!(vms, GaussianSpring(err_id; stiffness=K_REPEL_OBS, width=W_REPEL_OBS); id="Seg$(i)_Spr$(k)") 
            end
        end
        
        last_seg_pos_id = "Seg$(num_generated_segments)_Pos"
        add_coordinate!(vm, ConstCoord(current_ee_initial); id="Snake_Tip_Target_Fixed")
        add_coordinate!(vms, CoordDifference(".virtual_mechanism.$(last_seg_pos_id)", ".virtual_mechanism.Snake_Tip_Target_Fixed"); id="Snake_Tip_Ref_Err")
        add_component!(vms, LinearSpring(K_ATTR_TARGET, "Snake_Tip_Ref_Err"); id="Snake_Tip_Anchor_Spring")
        add_component!(vms, LinearDamper(10.0, "Snake_Tip_Ref_Err"); id="Snake_Tip_Anchor_Damp")

        # Robot-Obstacle interaction
        # Links robot da considerare
        links_robot = ["fr3_link3","fr3_link4", "fr3_link5", "fr3_link6", "fr3_link7", "fr3_link8", "fr3_hand"]
        
        # Punti intermedi aggiuntivi
        extra_points = Dict(
            "fr3_link4" => [SVector(-0.1, 0.20, 0.0), SVector(-0.1, 0.10, 0.0),SVector(-0.05, 0.05, 0.0),SVector(-0.1, 0.30, 0.0)],
        )

        for lnk in links_robot
            id_coord = "$(lnk)_origin"
            if !haskey(robot.coordinates, id_coord)
                add_coordinate!(robot, FrameOrigin(lnk); id=id_coord)
            end
            for (k, obs) in enumerate(current_obstacles)
                obs_name = "ObstaclePosition$(k)"
                add_coordinate!(vms, CoordDifference(".robot.$(lnk)_origin", ".virtual_mechanism.$(obs_name)"); id="$(lnk)_ObsErr$(k)")
                add_component!(vms, GaussianSpring("$(lnk)_ObsErr$(k)"; stiffness=-350.0, width=0.09); id="$(lnk)_ObsSpr$(k)")
            end
            
            # Repulsione da punti intermedi (NEW)
            if haskey(extra_points, lnk)
                for (idx, pt_offset) in enumerate(extra_points[lnk])
                    pt_id = "$(lnk)_mid$(idx)"
                    add_coordinate!(robot, FramePoint(lnk, pt_offset); id=pt_id)
                    for (k, obs) in enumerate(current_obstacles)
                        obs_name = "ObstaclePosition$(k)"
                        add_coordinate!(vms, CoordDifference(".robot.$(pt_id)", ".virtual_mechanism.$(obs_name)"); id="$(pt_id)_ObsErr$(k)")
                        add_component!(vms, GaussianSpring("$(pt_id)_ObsErr$(k)"; stiffness=-350.0, width=0.09); id="$(pt_id)_ObsSpr$(k)")
                    end
                end
            end
        end

        add_coordinate!(vm, ConstCoord(SVector(0.0)); id="SliderTarget_s")
        add_coordinate!(vms, CoordDifference(".virtual_mechanism.SliderCoord_s", ".virtual_mechanism.SliderTarget_s"); id="SliderDrivingError_s")
        add_component!(vms, TanhSpring("SliderDrivingError_s"; max_force=20.0, stiffness=350.0); id="SliderDrivingSpring") 
        add_component!(vms, LinearDamper(10.0, "SliderDrivingError_s"); id="SliderDrivingDamper")
        add_coordinate!(vm, ReferenceCoord(Ref(SVector(0.0))); id="RobotProgress_s_Ref")
        add_coordinate!(vms, CoordDifference(".virtual_mechanism.SliderCoord_s", ".virtual_mechanism.RobotProgress_s_Ref"); id="SliderFeedbackError_s")
        add_component!(vms, TanhSpring("SliderFeedbackError_s"; max_force = 18.0, stiffness=350.0); id="SliderFeedbackSpring")
        add_component!(vms, LinearDamper(10.0, "SliderFeedbackError_s"); id="SliderFeedbackDamper")
        add_coordinate!(vms, CoordDifference(".virtual_mechanism.SliderWorldPos_Ref", ".robot.TCP"); id="PathError")
        add_component!(vms, TanhSpring("PathError"; max_force=20.0, stiffness=350.0); id="PathSpring")
        add_component!(vms, LinearDamper(10.0, "PathError"); id="PathDamper")
        add_coordinate!(vms, CoordDifference(".virtual_mechanism.P_target_1_ref", ".robot.P_grip_2"); id="SErr1")
        add_coordinate!(vms, CoordDifference(".virtual_mechanism.P_target_2_ref", ".robot.P_grip_1"); id="SErr2")
        add_coordinate!(vms, CoordDifference(".virtual_mechanism.P_target_3_ref", ".robot.P_grip_3"); id="SErr3")
        for i in 1:3
            add_component!(vms, TanhSpring("SErr$i"; max_force=5.0, stiffness=150.0); id="SSpr$i")
            add_component!(vms, LinearDamper(20.0, "SErr$i"); id="SDmp$i") 
        end

        # Callbacks Fun
        function f_setup(cache)
            swp_ref = cache[get_compiled_coordID(cache, ".virtual_mechanism.SliderWorldPos_Ref")].coord_data.val
            p1_ref = cache[get_compiled_coordID(cache, ".virtual_mechanism.P_target_1_ref")].coord_data.val
            p2_ref = cache[get_compiled_coordID(cache, ".virtual_mechanism.P_target_2_ref")].coord_data.val
            p3_ref = cache[get_compiled_coordID(cache, ".virtual_mechanism.P_target_3_ref")].coord_data.val
            slider_s_id = get_compiled_coordID(cache, ".virtual_mechanism.SliderCoord_s")
            pivot_id = get_compiled_coordID(cache, ".virtual_mechanism.Pivot_Pos")
            seg_ids_compiled = [get_compiled_coordID(cache, ".virtual_mechanism.Seg$(i)_Pos") for i in 1:num_generated_segments]
            rob_prog_ref = cache[get_compiled_coordID(cache, ".virtual_mechanism.RobotProgress_s_Ref")].coord_data.val
            tcp_id = get_compiled_coordID(cache, ".robot.TCP") 
            return (swp_ref, p1_ref, p2_ref, p3_ref, slider_s_id, pivot_id, seg_ids_compiled, rob_prog_ref, tcp_id)
        end

        function f_control(cache, t, args, extra)
            (swp_ref, p1_ref, p2_ref, p3_ref, slider_s_id, pivot_id, seg_ids_compiled, rob_prog_ref, tcp_id) = args
            p_pivot = configuration(cache, pivot_id)
            p_segs = [configuration(cache, id) for id in seg_ids_compiled]
            points_path = pushfirst!(copy(p_segs), p_pivot)

            p_robot = configuration(cache, tcp_id)
            best_dist_sq = Inf
            s_robot_projected = 0.0
            current_s_proj = 0.0
            for k in 1:(length(points_path)-1)
                len_k = gen_results_lengths[k] 
                p_start = points_path[k]
                p_end = points_path[k+1]
                v_seg = p_end - p_start
                v_point = p_robot - p_start
                seg_len_sq = dot(v_seg, v_seg)
                if seg_len_sq > 1e-6
                    t_proj = dot(v_point, v_seg) / seg_len_sq
                    t_clamped = clamp(t_proj, 0.0, 1.0)
                else
                    t_clamped = 0.0
                end
                closest_pt = p_start + v_seg * t_clamped
                diff = closest_pt - p_robot
                dist_sq = dot(diff, diff)
                if dist_sq < best_dist_sq
                    best_dist_sq = dist_sq
                    s_robot_projected = current_s_proj + t_clamped * len_k
                end
                current_s_proj += len_k
            end
            rob_prog_ref[] = SVector(s_robot_projected)
            s_val = configuration(cache, slider_s_id)[1]
            s_clamped = clamp(s_val, 0.0, bar_length_total) 
            current_s = 0.0
            seg_index = 1
            ratio = 0.0 
            for i in 1:num_generated_segments
                len_i = gen_results_lengths[i]
                if s_clamped <= (current_s + len_i) || i == num_generated_segments
                    seg_index = i
                    s_local = s_clamped - current_s
                    ratio = clamp(s_local / len_i, 0.0, 1.0) 
                    break
                end
                current_s += len_i
            end
            p_start = points_path[seg_index]
            p_end = points_path[seg_index+1]
            pos_3D = p_start + (p_end - p_start) * ratio 
            swp_ref[] = pos_3D
            TARGET_SIDE = SVector(0., 1., 0.)
            TARGET_UP = SVector(1., 0., 0.)
            p1_ref[] = pos_3D + TARGET_SIDE * GRIP_BAR_LENGTH_HALF
            p2_ref[] = pos_3D - TARGET_SIDE * GRIP_BAR_LENGTH_HALF
            p3_ref[] = pos_3D + TARGET_UP * GRIP_TRIANGLE_HEIGHT
            return false
        end

        # Initial State Assembly
        q_vm_components = Float64[]
        push!(q_vm_components, gen_results_angles[1][1]) 
        push!(q_vm_components, 0.0)                      
        push!(q_vm_components, gen_results_angles[1][2]) 
        push!(q_vm_components, gen_results_lengths[1])   
        for i in 2:num_generated_segments
            push!(q_vm_components, gen_results_angles[i][1]) 
            push!(q_vm_components, gen_results_angles[i][2]) 
            push!(q_vm_components, gen_results_lengths[i])   
        end
        push!(q_vm_components, bar_length_total) 

        tspan = (0.0, 15.0)
        q_initial = (q_robot_full_start, q_vm_components)
        q̇_initial = (zeros(n_dof_rob), zeros(length(q_vm_components)))
        prob_sim = get_ode_problem(new_dynamics_cache(compile(vms)), VMRobotControl.DEFAULT_GRAVITY, q_initial, q̇_initial, tspan; f_setup, f_control) 
        
        println("   Avvio simulazione dinamica...")
        sol = solve(prob_sim, Tsit5(); maxiters=3e5, abstol=1e-5, reltol=1e-5)
        
        # ---------------------------------------------------------
        # 5. ANALISI RISULTATI E LOGGING
        # ---------------------------------------------------------
        println("   Analisi risultati...")
        
        analysis_cache = new_kinematics_cache(compile(vms))
        tcp_id_compiled = get_compiled_coordID(compile(vms), ".robot.TCP")
        pivot_id_compiled = get_compiled_coordID(compile(vms), ".virtual_mechanism.Pivot_Pos")
        
        # IDs per Robot Links per check collisioni (Segment-based)
        link_segments_frames = [
            ("fr3_link4_origin", "fr3_link5_origin"),
            ("fr3_link5_origin", "fr3_link6_origin"),
            ("fr3_link6_origin", "fr3_link7_origin"),
            ("fr3_link7_origin", "fr3_link8_origin"),
            ("fr3_link8_origin", "fr3_hand_origin")
        ]
        
        segment_ids = []
        for (start_name, end_name) in link_segments_frames
            id_start = get_compiled_coordID(compile(vms), ".robot.$start_name")
            id_end = get_compiled_coordID(compile(vms), ".robot.$end_name")
            push!(segment_ids, (id_start, id_end))
        end

        min_safe_dist = Inf
        completion_time = NaN
        is_completed = false
        completion_threshold = 0.10 # 10 cm tolerance
        
        t_eval = range(0.0, sol.t[end], length=500)
        
        for t_step in t_eval
            state = sol(t_step)
            n_tot = length(state) ÷ 2
            q_curr = state[1:n_tot]
            q_r = q_curr[1:config_size(compile(robot))]
            q_v = q_curr[config_size(compile(robot))+1:end]
            
            kinematics!(analysis_cache, t_step, (q_r, q_v))
            p_tcp = configuration(analysis_cache, tcp_id_compiled)
            p_target_final = configuration(analysis_cache, pivot_id_compiled)
            
            # 1. Check Success Time
            dist_to_goal = norm(p_tcp - p_target_final)
            if !is_completed && dist_to_goal < completion_threshold
                 completion_time = t_step
                 is_completed = true
            end
            
            # 2. Check Safety Distance (Minima assoluta su tutto il path)
            # Per statico: current_obstacles sono fissi
            for (id_start, id_end) in segment_ids
                p_start = configuration(analysis_cache, id_start)
                p_end = configuration(analysis_cache, id_end)
                
                v_seg = p_end - p_start
                seg_len_sq = dot(v_seg, v_seg)
                
                for obs_pos in current_obstacles
                    # Distance from point obs_pos to segment [p_start, p_end]
                    if seg_len_sq > 1e-6
                        t_proj = dot(obs_pos - p_start, v_seg) / seg_len_sq
                        t_clamped = clamp(t_proj, 0.0, 1.0)
                        closest_pt = p_start + v_seg * t_clamped
                    else
                        closest_pt = p_start
                    end
                    
                    # Distance between obstacle sphere surface and link capsule surface
                    # d = dist_center_to_center - (r_obs + r_link)
                    dist_surf = norm(obs_pos - closest_pt) - (LINK_RADIUS + OBS_RADIUS)
                    
                    if dist_surf < min_safe_dist
                        min_safe_dist = dist_surf
                    end
                end
            end
        end

        success_str = (is_completed && min_safe_dist > 0.0) ? "YES" : "NO"
        exec_time_str = isnan(completion_time) ? "NaN" : string(round(completion_time, digits=3))
        
        println("   --> SUCCESS: $success_str | Time: $exec_time_str s | MinDist: $(round(min_safe_dist, digits=3)) m")

        open(RESULTS_FILENAME, "a") do f
            write(f, "$simulation_counter\t$success_str\t$(round(t_planning, digits=3))\t$exec_time_str\t$(round(min_safe_dist, digits=4))\t$num_generated_segments\t$(round(bar_length_total, digits=3))\n")
        end
        
        # Log Database Recodr
        open(DATA_LOG_FILENAME, "a") do f
            if success_str == "NO"
                write(f, "RESULT: FAIL\n")
                write(f, "FAIL_TYPE: EXECUTION\n")
            else
                write(f, "RESULT: SUCCESS\n")
            end
            write(f, "Sim_ID: $simulation_counter\n")
            write(f, "Pivot: $current_pivot_point\n")
            write(f, "EE_Initial: $current_ee_initial\n")
            write(f, "Obstacles_Data: $current_obstacles_data\n")
            write(f, "Min_Safe_Dist: $min_safe_dist\n")
            
            reason_str = if success_str == "YES"
                "Success"
            elseif !is_completed
                "Not Completed"
            else
                "Collision"
            end
            write(f, "Reason: $reason_str\n")
            write(f, "--------------------------------------------------\n")
        end
        
    catch e
        if isa(e, InterruptException)
            rethrow(e)
        end
        println("   [ERROR] Exception detected during simulation $simulation_counter: ", e)
        # Log failure to database
        open(DATA_LOG_FILENAME, "a") do f
            write(f, "RESULT: FAIL\n")
            write(f, "FAIL_TYPE: EXCEPTION\n")
            write(f, "Sim_ID: $simulation_counter\n")
            write(f, "Reason: Exception: $e\n")
            write(f, "--------------------------------------------------\n")
        end
    end
    
    # Forza Garbage Collection per liberare memoria tra le iterazioni
    GC.gc()
end