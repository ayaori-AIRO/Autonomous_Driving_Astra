from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('display', default_value='true'),
        DeclareLaunchArgument('scenario', default_value='false'),
        DeclareLaunchArgument('result_path', default_value='~/.config/unity3d/DefaultCompany/UnitySim/scenario_result.json'),
        Node(package='astra_driver', executable='drive', output='screen',
             parameters=[{'display': ParameterValue(LaunchConfiguration('display'), value_type=bool),
                          'result_path': ParameterValue(LaunchConfiguration('result_path'), value_type=str),
                          'scenario': ParameterValue(LaunchConfiguration('scenario'), value_type=bool)}])
    ])
