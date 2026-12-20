FROM maniskill/base@sha256:ebe375d0242b5e980ac7be6c48c71782c597e88572bbf93c88c53b5c42aa656f

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

# The base already supplies CUDA, SAPIEN, MPlib 0.1.1 and Python 3.9.
# Share its PhysX library with the unprivileged user selected by Compose.
RUN mkdir -p /tmp/.sapien && cp -r /root/.sapien/physx /tmp/.sapien/
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Keep NumPy 1.26 and the version of ManiSkill used for the demonstrations.
RUN python -m pip install --no-deps rtree==1.4.1 coacd==1.0.7 fast_simplification==0.1.9
COPY docker/wheels/mani_skill-*.whl /tmp/
RUN python -m pip install --no-deps --force-reinstall /tmp/mani_skill-*.whl \
    && python -c "import mplib, sapien, mani_skill"

# SAPIEN stores the interactive camera settings next to its PhysX cache.
RUN chmod 1777 /tmp/.sapien
