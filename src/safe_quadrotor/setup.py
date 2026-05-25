import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'safe_quadrotor'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        
        # FIXED: Specifically targeting files, ignoring sub-directories
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'models'), glob('models/*.urdf')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.sdf')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='uzair',
    maintainer_email='uzair@todo.todo',
    description='CBF-CLF-QP quadrotor obstacle avoidance',
    license='Apache 2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'cbf_controller = safe_quadrotor.dynamic_cbf_qp:main'
        ],
    },
)
