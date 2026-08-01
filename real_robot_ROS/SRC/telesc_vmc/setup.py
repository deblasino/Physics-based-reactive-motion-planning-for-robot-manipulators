from setuptools import find_packages, setup

package_name = 'telesc_vmc'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='visitorsproject',
    maintainer_email='visitorsproject@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
        'vision_node=telesc_vmc.vision_node:main',
        'chain_visualizer=telesc_vmc.chain_visualizer:main',
        'vision_node_no_yolo=telesc_vmc.vision_node_no_yolo:main',
        'vision_target_only=telesc_vmc.vision_target_only:main',
        'optitrack_bridge=telesc_vmc.optitrack_bridge:main',
        ],
    },
)
