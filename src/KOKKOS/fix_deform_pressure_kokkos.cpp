// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#include "fix_deform_pressure_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "compute.h"
#include "kokkos.h"
#include "modify.h"

#include <type_traits>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

template<class DeviceType>
FixDeformPressureKokkos<DeviceType>::FixDeformPressureKokkos(LAMMPS *lmp, int narg, char **arg) :
  FixDeformPressure(lmp, narg, arg)
{
  kokkosable = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;

  // the fix itself reads and writes no per-atom data:
  // the kinetic energy is reduced by the temperature compute (temp/kk),
  // the pressure compute uses only global quantities, the atom
  // coordinates are remapped by DomainKokkos::x2lamda() / lamda2x(),
  // and with "remap v" the velocities of atoms crossing a periodic
  // boundary and of their ghost images are adjusted by DomainKokkos::pbc()
  // and the KOKKOS communication from domain->h_rate

  datamask_read = EMPTY_MASK;
  datamask_modify = EMPTY_MASK;

  // the base class created the internal temperature compute with the
  // plain "temp" style, which becomes temp/kk only with the -sf kk
  // command-line switch.  Recreate it as a KOKKOS style otherwise.

  if (tflag) {
    Compute *c = modify->get_compute_by_id(id_temp);
    if (c && !c->kokkosable) {
      modify->delete_compute(id_temp);
      const char *tempstyle =
        std::is_same_v<DeviceType,LMPDeviceType> ? "temp/kk" : "temp/kk/host";
      temperature = modify->add_compute(fmt::format("{} all {}", id_temp, tempstyle));
    }
  }
}

/* ----------------------------------------------------------------------
   warn if the temperature compute is not a KOKKOS style, e.g. when it
   was replaced with fix_modify temp
------------------------------------------------------------------------- */

template<class DeviceType>
void FixDeformPressureKokkos<DeviceType>::init()
{
  FixDeformPressure::init();
  if (pressure_flag)
    KokkosLMP::warn_nonkokkos_compute(lmp, style, temperature, "temperature");
}

/* ----------------------------------------------------------------------
   a temperature compute that is not a KOKKOS style reads the per-atom
   data on the host, so it is made current there before the base class
   evaluates temperature and pressure
------------------------------------------------------------------------- */

template<class DeviceType>
void FixDeformPressureKokkos<DeviceType>::update_box()
{
  if (pressure_flag && !temperature->kokkosable)
    atomKK->sync(temperature->execution_space, temperature->datamask_read);

  FixDeformPressure::update_box();
}

/* ----------------------------------------------------------------------
   the atom migration after a box flip runs on the host
------------------------------------------------------------------------- */

template<class DeviceType>
void FixDeformPressureKokkos<DeviceType>::migrate_atoms()
{
  atomKK->sync(Host, ALL_MASK);
  FixDeformPressure::migrate_atoms();
  atomKK->modified(Host, ALL_MASK);
}

/* ---------------------------------------------------------------------- */

namespace LAMMPS_NS {
template class FixDeformPressureKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class FixDeformPressureKokkos<LMPHostType>;
#endif
}
