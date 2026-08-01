from setuptools import setup, find_packages

setup(
    name='moire_graphene',
    version='0.0.2',
    author='Sasha Mary Darré-Pavlowsky',
    description="A continuum model package for twisted bilayer and monolayer graphene",
    packages=find_packages(),
    install_requires=[
        'numpy>=1.20',
        'scipy>=1.7',
        'matplotlib>=3.4',
        'joblib'
    ],
    author_email='sashamarydp@outlook.com',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/moire_graphene',
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.8',
)