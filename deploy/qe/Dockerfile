# syntax=docker/dockerfile:1
#
# Quantum ESPRESSO image (full suite, MPI) with GIPAW and optional
# ScaLAPACK, OpenMP, ELPA and libxc.
#
# Used by the dft.scf.v1 task: the daemon runs it through deploy/qe-docker.sh (docker.sock), which starts the MPI
# ranks inside this image with its own mpirun. Build it once (it is not started by `up`):
#   docker compose -f deploy/docker-compose.yml --profile build build qe-image
#
# Build (MPICH, all options on - default):
#   docker build -t qe:mpich .
# Build (OpenMPI):
#   docker build --build-arg MPI=openmpi -t qe:openmpi .
# Turn an option off with --build-arg WITH_<NAME>=no, where NAME is one of
# SCALAPACK, OPENMP, ELPA, LIBXC, GIPAW. ELPA requires ScaLAPACK.
#
# ScaLAPACK and ELPA are built from source against the selected MPI. Debian's
# MPICH-linked ScaLAPACK pulls in OpenMPI, and Debian's ELPA is OpenMPI-only.
#
# Needs network at build time (QE, GIPAW, ScaLAPACK, ELPA and Wannier90 are fetched).

ARG DEBIAN_TAG=trixie-slim

# ---------------------------------------------------------------- build stage
FROM debian:${DEBIAN_TAG} AS build

ARG MPI=mpich
ARG QE_VERSION=7.4.1
# Generic x86-64 target so the binaries run on any cluster node.
# Raise to x86-64-v3 only if every target CPU has AVX2.
ARG TARGET_ARCH=x86-64-v2
ARG WITH_SCALAPACK=yes
ARG WITH_OPENMP=yes
ARG WITH_ELPA=yes
ARG WITH_LIBXC=yes
ARG WITH_GIPAW=yes
ARG SCALAPACK_VERSION=2.2.2
ARG ELPA_VERSION=2022.11.001
ARG GIPAW_REF=7.4.1

RUN apt-get update \
 && if [ "$MPI" = "openmpi" ]; then MPI_PKGS="openmpi-bin libopenmpi-dev"; \
    else MPI_PKGS="mpich libmpich-dev"; fi \
 && EXTRA="" \
 && if [ "$WITH_SCALAPACK" = yes ]; then EXTRA="$EXTRA cmake"; fi \
 && if [ "$WITH_LIBXC" = yes ]; then EXTRA="$EXTRA libxc-dev"; fi \
 && apt-get install -y --no-install-recommends \
      build-essential gfortran make wget git ca-certificates \
      libopenblas-dev libfftw3-dev $MPI_PKGS $EXTRA \
 && rm -rf /var/lib/apt/lists/* \
 && if [ "$MPI" = "mpich" ] && dpkg -s openmpi-bin >/dev/null 2>&1; then \
      echo "OpenMPI was pulled in by a dependency; the MPICH image must not contain it"; exit 1; fi

WORKDIR /src
RUN mkdir -p /opt/qe/lib /opt/scalapack /opt/elpa

# ScaLAPACK (includes BLACS), built against the selected MPI.
RUN <<EOF
set -e
if [ "$WITH_SCALAPACK" = yes ]; then
  wget -qO- "https://github.com/Reference-ScaLAPACK/scalapack/archive/refs/tags/v${SCALAPACK_VERSION}.tar.gz" | tar xz
  cmake -S scalapack-${SCALAPACK_VERSION} -B scalapack-build \
    -DCMAKE_C_COMPILER=mpicc -DCMAKE_Fortran_COMPILER=mpif90 \
    -DCMAKE_C_FLAGS="-O2 -march=${TARGET_ARCH} -Wno-error=implicit-function-declaration" \
    -DCMAKE_Fortran_FLAGS="-O2 -march=${TARGET_ARCH}" \
    -DBUILD_SHARED_LIBS=ON -DSCALAPACK_BUILD_TESTS=OFF \
    -DBLAS_LIBRARIES=/usr/lib/x86_64-linux-gnu/libopenblas.so \
    -DLAPACK_LIBRARIES=/usr/lib/x86_64-linux-gnu/libopenblas.so \
    -DCMAKE_INSTALL_PREFIX=/opt/scalapack
  cmake --build scalapack-build -j"$(nproc)"
  cmake --install scalapack-build
  cp -P /opt/scalapack/lib/*.so* /opt/qe/lib/
  rm -rf scalapack-build scalapack-${SCALAPACK_VERSION}
fi
EOF

# ELPA, built against the ScaLAPACK above and the selected MPI.
RUN <<EOF
set -e
if [ "$WITH_ELPA" = yes ]; then
  if [ "$WITH_SCALAPACK" != yes ]; then echo "ELPA needs ScaLAPACK (WITH_SCALAPACK=yes)" >&2; exit 1; fi
  if [ "$WITH_OPENMP" = yes ]; then OMP=--enable-openmp; else OMP=--disable-openmp; fi
  wget -qO- "https://elpa.mpcdf.mpg.de/software/tarball-archive/Releases/${ELPA_VERSION}/elpa-${ELPA_VERSION}.tar.gz" | tar xz
  cd elpa-${ELPA_VERSION}
  CC=mpicc FC=mpif90 CFLAGS="-O2 -march=${TARGET_ARCH}" FCFLAGS="-O2 -march=${TARGET_ARCH}" \
    LIBS="-L/opt/scalapack/lib -lscalapack -lopenblas" \
    ./configure --prefix=/opt/elpa $OMP \
      --disable-avx --disable-avx2 --disable-avx512 --disable-sse --disable-sse-assembly \
      --disable-doxygen-doc --disable-c-tests --disable-cpp-tests
  make -j"$(nproc)"
  make install
  cp -P /opt/elpa/lib/*.so* /opt/qe/lib/
  cd /src && rm -rf elpa-${ELPA_VERSION}
fi
EOF

RUN wget -qO- "https://gitlab.com/QEF/q-e/-/archive/qe-${QE_VERSION}/q-e-qe-${QE_VERSION}.tar.gz" \
    | tar xz --strip-components=1

RUN <<EOF
set -e
OPTS="--enable-parallel"
if [ "$WITH_SCALAPACK" = yes ]; then
  OPTS="$OPTS --with-scalapack=yes"
  export SCALAPACK_LIBS="-L/opt/scalapack/lib -lscalapack"
else
  OPTS="$OPTS --with-scalapack=no"
fi
if [ "$WITH_OPENMP" = yes ]; then OPTS="$OPTS --enable-openmp"; fi
if [ "$WITH_ELPA" = yes ]; then
  if [ "$WITH_OPENMP" = yes ]; then
    ELPA_LIB=/opt/elpa/lib/libelpa_openmp.so
    ELPA_INC=$(ls -d /opt/elpa/include/elpa_openmp-*/modules)
  else
    ELPA_LIB=/opt/elpa/lib/libelpa.so
    ELPA_INC=$(ls -d /opt/elpa/include/elpa-*/modules)
  fi
  OPTS="$OPTS --with-elpa-include=$ELPA_INC --with-elpa-lib=$ELPA_LIB"
fi
if [ "$WITH_LIBXC" = yes ]; then OPTS="$OPTS --with-libxc --with-libxc-prefix=/usr"; fi
./configure \
  MPIF90=mpif90 CC=mpicc \
  FFLAGS="-O2 -march=${TARGET_ARCH} -mtune=generic" \
  CFLAGS="-O2 -march=${TARGET_ARCH} -mtune=generic" \
  $OPTS
make -j"$(nproc)" all
make -j"$(nproc)" w90
mkdir -p /opt/qe/bin
cp bin/*.x /opt/qe/bin/
strip --strip-unneeded /opt/qe/bin/*.x
EOF

# GIPAW plugin (gipaw.x), built against the QE tree above.
RUN <<EOF
set -e
if [ "$WITH_GIPAW" = yes ]; then
  git clone --depth 1 --branch "$GIPAW_REF" https://github.com/dceresoli/qe-gipaw.git /src/qe-gipaw
  cd /src/qe-gipaw
  ./configure --with-qe-source=/src
  make -j"$(nproc)"
  cp bin/gipaw.x /opt/qe/bin/
  strip --strip-unneeded /opt/qe/bin/gipaw.x
fi
EOF

# -------------------------------------------------------------- runtime stage
FROM debian:${DEBIAN_TAG}

ARG MPI=mpich
ARG WITH_LIBXC=yes

RUN apt-get update \
 && if [ "$MPI" = "openmpi" ]; then MPI_PKGS="openmpi-bin"; \
    else MPI_PKGS="mpich"; fi \
 && EXTRA="" \
 && if [ "$WITH_LIBXC" = yes ]; then EXTRA="$EXTRA libxc9"; fi \
 && apt-get install -y --no-install-recommends \
      $MPI_PKGS \
      libopenblas0-pthread libfftw3-double3 libgfortran5 libgomp1 $EXTRA \
 && rm -rf /var/lib/apt/lists/* /usr/share/doc /usr/share/man /usr/share/locale

COPY --from=build /opt/qe/bin /opt/qe/bin
COPY --from=build /opt/qe/lib /opt/qe/lib
RUN echo /opt/qe/lib > /etc/ld.so.conf.d/qe.conf && ldconfig

# Fail the build if any binary has an unresolved shared library.
RUN for x in /opt/qe/bin/*.x; do \
      if ldd "$x" | grep -q "not found"; then echo "Missing libs for $x"; ldd "$x"; exit 1; fi; \
    done

# Non-root user avoids root-in-container MPI complaints (Apptainer ignores this).
RUN useradd -m -u 1000 qe
USER qe

ENV PATH=/opt/qe/bin:$PATH \
    OMP_NUM_THREADS=1 \
    ESPRESSO_PSEUDO=/pseudo

WORKDIR /work
CMD ["pw.x", "-h"]
