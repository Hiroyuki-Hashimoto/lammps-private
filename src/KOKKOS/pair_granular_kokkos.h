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

#ifdef PAIR_CLASS
// clang-format off
PairStyle(granular/kk,PairGranularKokkos<LMPDeviceType>);
PairStyle(granular/kk/device,PairGranularKokkos<LMPDeviceType>);
PairStyle(granular/kk/host,PairGranularKokkos<LMPHostType>);
// clang-format on
#else

// clang-format off
#ifndef LMP_PAIR_GRANULAR_KOKKOS_H
#define LMP_PAIR_GRANULAR_KOKKOS_H

#include "pair_granular.h"
#include "pair_kokkos.h"
#include "kokkos_type.h"

namespace LAMMPS_NS {

template <class DeviceType>
class FixNeighHistoryKokkos;

template<int NEIGHFLAG, int NEWTON_PAIR, int VFLAG, int HISTORYUPDATE>
struct TagPairGranularCompute {};

template <class DeviceType>
class PairGranularKokkos : public PairGranular {
 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;
  typedef EV_FLOAT value_type;

  // contact model parameters of one pair of atom types

  struct params_granular {
    KK_FLOAT kn;          // Hertz normal stiffness, 4/3 E*
    KK_FLOAT damp;        // normal damping coefficient (Tsuji form)
    KK_FLOAT kt;          // Mindlin tangential stiffness
    KK_FLOAT xt;          // tangential damping scale factor
    KK_FLOAT mu;          // Coulomb friction coefficient
    int rescale_flag;     // 1 = mindlin_rescale/force, 0 = mindlin/force
    int history_index;    // first history value of the tangential model
    KOKKOS_INLINE_FUNCTION
    params_granular() {
      kn = damp = kt = xt = mu = 0;
      rescale_flag = history_index = 0;
    }
  };

  PairGranularKokkos(class LAMMPS *);
  ~PairGranularKokkos() override;
  void compute(int, int) override;
  void init_style() override;
  double init_one(int, int) override;

  template<int NEIGHFLAG, int NEWTON_PAIR, int VFLAG, int HISTORYUPDATE>
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void operator()(TagPairGranularCompute<NEIGHFLAG,NEWTON_PAIR,VFLAG,HISTORYUPDATE>, const int, EV_FLOAT &ev) const;
  template<int NEIGHFLAG, int NEWTON_PAIR, int VFLAG, int HISTORYUPDATE>
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void operator()(TagPairGranularCompute<NEIGHFLAG,NEWTON_PAIR,VFLAG,HISTORYUPDATE>, const int) const;

  template<int NEIGHFLAG, int NEWTON_PAIR>
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void ev_tally_xyz(EV_FLOAT &ev, int i, int j,
                    KK_FLOAT fx, KK_FLOAT fy, KK_FLOAT fz,
                    KK_FLOAT delx, KK_FLOAT dely, KK_FLOAT delz) const;

 protected:
  typename AT::t_kkfloat_1d_3_lr_randomread x;
  typename AT::t_kkfloat_1d_3_randomread v;
  typename AT::t_kkfloat_1d_3_randomread omega;
  typename AT::t_kkacc_1d_3 f;
  typename AT::t_kkacc_1d_3 torque;
  typename AT::t_int_1d_randomread type;
  typename AT::t_int_1d_randomread mask;
  typename AT::t_kkfloat_1d_randomread rmass;
  typename AT::t_kkfloat_1d_randomread radius;

  DAT::ttransform_kkacc_1d k_eatom;
  DAT::ttransform_kkacc_1d_6 k_vatom;
  typename AT::t_kkacc_1d d_eatom;
  typename AT::t_kkacc_1d_6 d_vatom;

  typename AT::t_neighbors_2d d_neighbors;
  typename AT::t_int_1d_randomread d_ilist;
  typename AT::t_int_1d_randomread d_numneigh;

  typename AT::t_int_2d d_firsttouch;
  typename AT::t_kkfloat_2d d_firsthistory;

  Kokkos::DualView<params_granular**,Kokkos::LayoutRight,DeviceType> k_params;
  typename Kokkos::DualView<params_granular**,Kokkos::LayoutRight,DeviceType>::t_dev_const_um params;

  int newton_pair;
  int neighflag;
  int nlocal,nall,eflag,vflag;
  int size_history_kk;
  int params_ready;

  KK_FLOAT dt_kk;

  FixNeighHistoryKokkos<DeviceType> *fix_historyKK;

  void check_models();
  void setup_history();
  void setup_params();

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  int sbmask(const int& j) const {return j >> SBBITS & 3;}
};

}

#endif
#endif

