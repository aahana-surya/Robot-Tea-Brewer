from setuptools import find_packages, setup

package_name = 'robot_tea_brewer'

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
    maintainer='lindenna',
    maintainer_email='lindenna@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'tea_bag_detector = robot_tea_brewer.tea_bag_detector:main',
            'head_scan = robot_tea_brewer.head_scan:main',
            'tag_localizer = robot_tea_brewer.tag_localizer:main',
            'pregrasp = robot_tea_brewer.pregrasp:main',
            'grasp = robot_tea_brewer.grasp:main',
            'steep_tea = robot_tea_brewer.steep_tea:main',
            'pour_milk = robot_tea_brewer.pour_milk:main',
            'yolo_basic = robot_tea_brewer.yolo_basic:main',
            'yolo_world_localizer = robot_tea_brewer.yolo_world_localizer:main',
        ],
    },
)
