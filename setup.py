from typing import List

from setuptools import find_packages, setup


def get_requirements() -> List[str]:
    """Return runtime dependencies from requirements.txt."""
    requirements: List[str] = []
    try:
        with open("requirements.txt", "r", encoding="utf-8") as file:
            for line in file:
                requirement = line.strip()
                if requirement and not requirement.startswith("#") and requirement != "-e .":
                    requirements.append(requirement)
    except FileNotFoundError:
        pass
    return requirements


setup(
    name="network-security",
    version="0.1.0",
    author="Aditya Boken",
    author_email="aditya.boken1@gmail.com",
    description="End-to-end phishing URL detection ML pipeline and FastAPI inference service",
    packages=find_packages(exclude=["tests*", "notebooks*"]),
    python_requires=">=3.10",
    install_requires=get_requirements(),
)
