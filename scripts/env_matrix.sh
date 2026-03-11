#!/usr/bin/env bash

# Shared MATRiX ROS environment for manual use and OpenClaw sessions.
set +u
export AMENT_TRACE_SETUP_FILES=""
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=89
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
