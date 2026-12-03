/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(deform/pressure/kk,FixDeformPressureKokkos<LMPDeviceType>);
FixStyle(deform/pressure/kk/device,FixDeformPressureKokkos<LMPDeviceType>);
FixStyle(deform/pressure/kk/host,FixDeformPressureKokkos<LMPHostType>);
// clang-format on
#else

#ifndef LMP_FIX_DEFORM_PRESSURE_KOKKOS_H
#define LMP_FIX_DEFORM_PRESSURE_KOKKOS_H

#include "fix_deform_pressure.h"
#include "kokkos_type.h"

namespace LAMMPS_NS {

template <class DeviceType> class FixDeformPressureKokkos : public FixDeformPressure {
 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;

  FixDeformPressureKokkos(class LAMMPS *, int, char **);

  void init() override;
  void migrate_atoms() override;

 protected:
  void update_box() override;
};

}    // namespace LAMMPS_NS

#endif
#endif
