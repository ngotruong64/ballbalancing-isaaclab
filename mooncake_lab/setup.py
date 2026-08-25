from setuptools import find_packages, setup

setup(
    name="mooncake_isaaclab",
    version="0.1.0",
    packages=find_packages(where="source"),
    package_dir={"": "source"},
    include_package_data=True,
    package_data={"mooncake_isaaclab": ["agents/*.yaml"]},
)
