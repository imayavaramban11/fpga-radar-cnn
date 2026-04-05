# ============================================================
#  Vivado Simulation TCL Script for Radar CNN
# ============================================================
#  Usage in Vivado Tcl Console:
#    cd D:/PROJECTS/fpga
#    source sim_vivado.tcl
# ============================================================

# --- Create project ---
create_project radar_cnn_sim ./vivado_sim -part xc7a35tcpg236-1 -force

# --- Add RTL sources ---
add_files -fileset sources_1 {
    rtl/relu.v
    rtl/maxpool2d.v
    rtl/conv2d.v
    rtl/fc_layer.v
    rtl/radar_cnn_top.v
}

# --- Add testbench ---
add_files -fileset sim_1 {
    tb/tb_radar_cnn.v
}

# --- Copy .mem files to simulation directory ---
file copy -force outputs/weights/conv1.mem vivado_sim/
file copy -force outputs/weights/conv2.mem vivado_sim/
file copy -force outputs/weights/conv3.mem vivado_sim/
file copy -force outputs/weights/fc1.mem   vivado_sim/
file copy -force outputs/weights/fc2.mem   vivado_sim/
file copy -force tb/test_input.mem         vivado_sim/

# --- Set top module ---
set_property top tb_radar_cnn [get_filesets sim_1]

# --- Run behavioral simulation ---
puts "Starting behavioral simulation..."
launch_simulation -mode behavioral
run 100ms

puts "============================================================"
puts "  Simulation complete. Check Tcl Console for results."
puts "============================================================"
