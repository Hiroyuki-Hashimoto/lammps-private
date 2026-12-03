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

#include "pair_granular_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "error.h"
#include "fix_neigh_history_kokkos.h"
#include "force.h"
#include "gran_sub_mod.h"
#include "gran_sub_mod_damping.h"
#include "gran_sub_mod_normal.h"
#include "gran_sub_mod_tangential.h"
#include "granular_model.h"
#include "kokkos.h"
#include "memory_kokkos.h"
#include "modify.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"

using namespace LAMMPS_NS;
using namespace Granular_NS;

static constexpr double EPSILON = 1e-10;    // same threshold as the CPU Mindlin models

/* ---------------------------------------------------------------------- */

template<class DeviceType>
PairGranularKokkos<DeviceType>::PairGranularKokkos(LAMMPS *lmp) : PairGranular(lmp)
{
  kokkosable = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | V_MASK | OMEGA_MASK | F_MASK | TORQUE_MASK | TYPE_MASK | MASK_MASK | ENERGY_MASK | VIRIAL_MASK | RMASS_MASK | RADIUS_MASK;
  datamask_modify = F_MASK | TORQUE_MASK | ENERGY_MASK | VIRIAL_MASK;

  fix_historyKK = nullptr;
  size_history_kk = 0;
  params_ready = 0;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
PairGranularKokkos<DeviceType>::~PairGranularKokkos()
{
  if (copymode) return;

  if (allocated) {
    memoryKK->destroy_kokkos(k_eatom,eatom);
    memoryKK->destroy_kokkos(k_vatom,vatom);
    eatom = nullptr;
    vatom = nullptr;
  }
}

/* ----------------------------------------------------------------------
   stop with an error for contact models the KOKKOS kernel does not compute
------------------------------------------------------------------------- */

template<class DeviceType>
void PairGranularKokkos<DeviceType>::check_models()
{
  for (int n = 0; n < nmodels; n++) {
    GranularModel *model = models_list[n];
    if (!model) continue;

    const std::string &normal = model->normal_model->name;
    const std::string &damping = model->damping_model->name;
    const std::string &tangential = model->tangential_model->name;

    if (normal != "hertz/material")
      error->all(FLERR, "Pair style granular/kk supports only the hertz/material normal "
                 "contact model, not {}", normal);
    if (damping != "coeff_restitution")
      error->all(FLERR, "Pair style granular/kk supports only the coeff_restitution "
                 "damping model, not {}", damping);
    if ((tangential != "mindlin/force") && (tangential != "mindlin_rescale/force"))
      error->all(FLERR, "Pair style granular/kk supports only the mindlin/force or "
                 "mindlin_rescale/force tangential models, not {}", tangential);
    if (model->sub_models[ROLLING]->name != "none")
      error->all(FLERR, "Pair style granular/kk does not support rolling resistance models");
    if (model->sub_models[TWISTING]->name != "none")
      error->all(FLERR, "Pair style granular/kk does not support twisting resistance models");
    if (model->sub_models[HEAT]->name != "none")
      error->all(FLERR, "Pair style granular/kk does not support heat conduction models");
    if (model->limit_damping)
      error->all(FLERR, "Pair style granular/kk does not support the limit_damping keyword");
    if (model->synchronized_verlet)
      error->all(FLERR, "Pair style granular/kk does not support the synchronized_verlet keyword");
    if (model->beyond_contact)
      error->all(FLERR, "Pair style granular/kk does not support contact models that act "
                 "beyond the overlap of the particles");
  }
}

/* ----------------------------------------------------------------------
   determine the size of the contact history like PairGranular::init_style()
   and create the KOKKOS version of fix neigh/history to store it.  this must
   happen before PairGranular::init_style(), which otherwise creates the
   plain fix neigh/history in place of the dummy fix.
------------------------------------------------------------------------- */

template<class DeviceType>
void PairGranularKokkos<DeviceType>::setup_history()
{
  int size_max[NSUBMODELS] = {0};
  for (int n = 0; n < nmodels; n++)
    for (int i = 0; i < NSUBMODELS; i++)
      size_max[i] = MAX(size_max[i], models_list[n]->sub_models[i]->size_history);

  int nhistory = 0;
  for (int i = 0; i < NSUBMODELS; i++) nhistory += size_max[i];
  nhistory = MAX(nhistory, 1);

  if (fix_history == nullptr) {
    delete[] id_history;
    id_history = utils::strdup(fmt::format("NEIGH_HISTORY_GRANULAR{}", instance_index()));
    auto cmd = std::string(id_history) + " all ";
    if (execution_space == Device)
      cmd += "NEIGH_HISTORY/KK/DEVICE ";
    else
      cmd += "NEIGH_HISTORY/KK/HOST ";
    cmd += std::to_string(nhistory);
    fix_history = dynamic_cast<FixNeighHistory *>(modify->replace_fix(id_dummy, cmd, 1));
    if (!fix_history)
      error->all(FLERR, "Could not create the contact history storage of pair style granular/kk");
    fix_history->pair = this;
  } else if (fix_history->get_dnum() != nhistory) {
    error->all(FLERR, "Pair style granular/kk cannot change the number of contact history "
               "values between runs");
  }
}

/* ----------------------------------------------------------------------
   init specific to this pair style
------------------------------------------------------------------------- */

template<class DeviceType>
void PairGranularKokkos<DeviceType>::init_style()
{
  check_models();
  setup_history();

  PairGranular::init_style();

  // setup_history() has created fix_history as the KOKKOS version of fix
  // neigh/history for the execution space of this pair style

  if (!fix_history->kokkosable)
    error->all(FLERR, "Pair style granular/kk requires the KOKKOS version of fix neigh/history");
  fix_historyKK = (FixNeighHistoryKokkos<DeviceType> *) fix_history;

  // adjust neighbor list request for KOKKOS

  neighflag = lmp->kokkos->neighflag;
  auto request = neighbor->find_request(this);
  request->set_kokkos_host(std::is_same_v<DeviceType,LMPHostType> &&
                           !std::is_same_v<DeviceType,LMPDeviceType>);
  request->set_kokkos_device(std::is_same_v<DeviceType,LMPDeviceType>);
  if ((neighflag != HALF) && (neighflag != HALFTHREAD))
    error->all(FLERR, "Pair style granular/kk requires a half neighbor list "
               "(package kokkos neigh half)");
  if (force->newton_pair)
    error->all(FLERR, "Pair style granular/kk requires newton pair off");
  if (!fix_rigid.empty())
    error->all(FLERR, "Pair style granular/kk cannot be used together with rigid body fixes");

  // factors that turn the history of a contact into the history seen by the
  // partner atom: the negative for all values except where a sub model sets
  // a different factor (e.g. the contact radius stored by mindlin_rescale/force)

  size_history_kk = size_history;
  for (int k = 0; k < size_history; k++) fix_historyKK->set_transfer_factor(k, -1.0);
  for (int n = 0; n < nmodels; n++) {
    for (int m = 0; m < NSUBMODELS; m++) {
      GranSubMod *sub = models_list[n]->sub_models[m];
      if (!sub->nondefault_history_transfer) continue;
      for (int k = 0; k < sub->size_history; k++)
        fix_historyKK->set_transfer_factor(sub->history_index + k, sub->transfer_history_factor[k]);
    }
  }

  params_ready = 0;
}

/* ----------------------------------------------------------------------
   init for one type pair i,j and corresponding j,i
------------------------------------------------------------------------- */

template<class DeviceType>
double PairGranularKokkos<DeviceType>::init_one(int i, int j)
{
  double cutone = PairGranular::init_one(i,j);
  params_ready = 0;
  return cutone;
}

/* ----------------------------------------------------------------------
   copy the parameters of the contact model of each pair of atom types
   into a table on the device.  this is done once all models, including
   those with mixed coefficients from init_one(), are set up.
------------------------------------------------------------------------- */

template<class DeviceType>
void PairGranularKokkos<DeviceType>::setup_params()
{
  check_models();

  const int n = atom->ntypes;
  if (((int) k_params.extent(0) != n+1) || ((int) k_params.extent(1) != n+1))
    k_params = Kokkos::DualView<params_granular**,Kokkos::LayoutRight,DeviceType>("PairGranular::params",n+1,n+1);

  auto h_params = k_params.view_host();
  for (int i = 1; i <= n; i++) {
    for (int j = 1; j <= n; j++) {
      GranularModel *model = models_list[types_indices[i][j]];
      auto *normal = dynamic_cast<GranSubModNormalHertz *>(model->normal_model);
      if (!normal)
        error->all(FLERR, "Pair style granular/kk supports only the hertz/material normal "
                   "contact model");

      params_granular p;
      p.kn = static_cast<KK_FLOAT>(normal->get_k());
      p.damp = static_cast<KK_FLOAT>(model->damping_model->get_damp());
      p.kt = static_cast<KK_FLOAT>(model->tangential_model->get_k());
      // the Mindlin models store xt and mu as the second and third coefficients
      p.xt = static_cast<KK_FLOAT>(model->tangential_model->coeffs[1]);
      p.mu = static_cast<KK_FLOAT>(model->tangential_model->coeffs[2]);
      p.rescale_flag = (model->tangential_model->name == "mindlin_rescale/force") ? 1 : 0;
      p.history_index = model->tangential_model->history_index;
      h_params(i,j) = p;
    }
  }

  k_params.modify_host();
  k_params.template sync<DeviceType>();
  params = k_params.template view<DeviceType>();
  params_ready = 1;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairGranularKokkos<DeviceType>::compute(int eflag_in, int vflag_in)
{
  if (!params_ready) setup_params();

  copymode = 1;

  eflag = eflag_in;
  vflag = vflag_in;

  ev_init(eflag,vflag,0);

  const int history_update = (update->setupflag == 0) ? 1 : 0;

  // reallocate per-atom arrays if necessary

  if (eflag_atom) {
    memoryKK->destroy_kokkos(k_eatom,eatom);
    memoryKK->create_kokkos(k_eatom,eatom,maxeatom,"pair:eatom");
    d_eatom = k_eatom.view<DeviceType>();
  }
  if (vflag_atom) {
    memoryKK->destroy_kokkos(k_vatom,vatom);
    memoryKK->create_kokkos(k_vatom,vatom,maxvatom,"pair:vatom");
    d_vatom = k_vatom.view<DeviceType>();
  }

  atomKK->sync(execution_space,datamask_read);
  if (eflag || vflag) atomKK->modified(execution_space,datamask_modify);
  else atomKK->modified(execution_space,F_MASK | TORQUE_MASK);

  x = atomKK->k_x.view<DeviceType>();
  v = atomKK->k_v.view<DeviceType>();
  omega = atomKK->k_omega.view<DeviceType>();
  f = atomKK->k_f.view<DeviceType>();
  torque = atomKK->k_torque.view<DeviceType>();
  type = atomKK->k_type.view<DeviceType>();
  mask = atomKK->k_mask.view<DeviceType>();
  rmass = atomKK->k_rmass.view<DeviceType>();
  radius = atomKK->k_radius.view<DeviceType>();
  nlocal = atom->nlocal;
  nall = atom->nlocal + atom->nghost;
  newton_pair = force->newton_pair;
  special_lj[0] = force->special_lj[0];
  special_lj[1] = force->special_lj[1];
  special_lj[2] = force->special_lj[2];
  special_lj[3] = force->special_lj[3];
  dt_kk = static_cast<KK_FLOAT>(update->dt);

  int inum = list->inum;
  NeighListKokkos<DeviceType>* k_list = static_cast<NeighListKokkos<DeviceType>*>(list);
  d_numneigh = k_list->d_numneigh;
  d_neighbors = k_list->d_neighbors;
  d_ilist = k_list->d_ilist;

  fix_historyKK->k_firstflag.template sync<DeviceType>();
  fix_historyKK->k_firstvalue.template sync<DeviceType>();

  d_firsttouch = fix_historyKK->k_firstflag.template view<DeviceType>();
  d_firsthistory = fix_historyKK->k_firstvalue.template view<DeviceType>();

  EV_FLOAT ev;

  if (neighflag == HALF) {
    if (vflag_either) {
      if (history_update)
        Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagPairGranularCompute<HALF,0,1,1>>(0,inum),*this, ev);
      else
        Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagPairGranularCompute<HALF,0,1,0>>(0,inum),*this, ev);
    } else {
      if (history_update)
        Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagPairGranularCompute<HALF,0,0,1>>(0,inum),*this);
      else
        Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagPairGranularCompute<HALF,0,0,0>>(0,inum),*this);
    }
  } else { // HALFTHREAD
    if (vflag_either) {
      if (history_update)
        Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagPairGranularCompute<HALFTHREAD,0,1,1>>(0,inum),*this, ev);
      else
        Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagPairGranularCompute<HALFTHREAD,0,1,0>>(0,inum),*this, ev);
    } else {
      if (history_update)
        Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagPairGranularCompute<HALFTHREAD,0,0,1>>(0,inum),*this);
      else
        Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagPairGranularCompute<HALFTHREAD,0,0,0>>(0,inum),*this);
    }
  }

  fix_historyKK->k_firstflag.template modify<DeviceType>();
  fix_historyKK->k_firstvalue.template modify<DeviceType>();

  // granular styles have no pair energy: the per-atom energy view stays the
  // zeros it was created with, so there is nothing to claim or copy back

  if (vflag_global) {
    virial[0] += static_cast<double>(ev.v[0]);
    virial[1] += static_cast<double>(ev.v[1]);
    virial[2] += static_cast<double>(ev.v[2]);
    virial[3] += static_cast<double>(ev.v[3]);
    virial[4] += static_cast<double>(ev.v[4]);
    virial[5] += static_cast<double>(ev.v[5]);
  }

  if (vflag_atom) {
    k_vatom.template modify<DeviceType>();
    k_vatom.sync_host();
  }

  copymode = 0;
}

/* ----------------------------------------------------------------------
   contact forces of all neighbors of one atom.  the arithmetic follows
   GranularModel::calculate_forces() with the hertz/material normal model,
   the coeff_restitution damping model and the mindlin/force or
   mindlin_rescale/force tangential models, in the same order of operations
------------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int NEWTON_PAIR, int VFLAG, int HISTORYUPDATE>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void PairGranularKokkos<DeviceType>::operator()(TagPairGranularCompute<NEIGHFLAG,NEWTON_PAIR,VFLAG,HISTORYUPDATE>, const int ii, EV_FLOAT &ev) const {

  // The f and torque arrays are atomic for Half/Thread neighbor style
  Kokkos::View<KK_ACC_FLOAT*[3], typename DAT::t_kkacc_1d_3::array_layout,typename KKDevice<DeviceType>::value,Kokkos::MemoryTraits<AtomicF<NEIGHFLAG>::value> > a_f = f;
  Kokkos::View<KK_ACC_FLOAT*[3], typename DAT::t_kkacc_1d_3::array_layout,typename KKDevice<DeviceType>::value,Kokkos::MemoryTraits<AtomicF<NEIGHFLAG>::value> > a_torque = torque;

  const int i = d_ilist[ii];
  const KK_FLOAT xtmp = x(i,0);
  const KK_FLOAT ytmp = x(i,1);
  const KK_FLOAT ztmp = x(i,2);
  const int itype = type[i];
  const KK_FLOAT imass = rmass[i];
  const KK_FLOAT irad = radius[i];
  const int jnum = d_numneigh[i];
  const int mask_i = mask[i];

  const KK_FLOAT vx_i = v(i,0);
  const KK_FLOAT vy_i = v(i,1);
  const KK_FLOAT vz_i = v(i,2);

  const KK_FLOAT omegax_i = omega(i,0);
  const KK_FLOAT omegay_i = omega(i,1);
  const KK_FLOAT omegaz_i = omega(i,2);

  KK_ACC_FLOAT fx_i = 0.0;
  KK_ACC_FLOAT fy_i = 0.0;
  KK_ACC_FLOAT fz_i = 0.0;

  KK_ACC_FLOAT torquex_i = 0.0;
  KK_ACC_FLOAT torquey_i = 0.0;
  KK_ACC_FLOAT torquez_i = 0.0;

  for (int jj = 0; jj < jnum; jj++) {
    int j = d_neighbors(i,jj);
    const KK_FLOAT factor_lj = static_cast<KK_FLOAT>(special_lj[sbmask(j)]);
    j &= NEIGHMASK;

    if (factor_lj == 0) continue;

    // geometry, see GranularModel::check_contact()

    const KK_FLOAT dx0 = xtmp - x(j,0);
    const KK_FLOAT dx1 = ytmp - x(j,1);
    const KK_FLOAT dx2 = ztmp - x(j,2);
    const KK_FLOAT rsq = dx0*dx0 + dx1*dx1 + dx2*dx2;
    const KK_FLOAT jrad = radius[j];
    const KK_FLOAT radsum = irad + jrad;

    if (rsq >= radsum*radsum) {
      d_firsttouch(i,jj) = 0;
      for (int k = 0; k < size_history_kk; k++) d_firsthistory(i,size_history_kk*jj+k) = 0;
      continue;
    }

    d_firsttouch(i,jj) = 1;

    const int jtype = type[j];
    const params_granular &p = params(itype,jtype);

    const KK_FLOAT Reff = irad*jrad/radsum;
    const KK_FLOAT r = Kokkos::sqrt(rsq);
    const KK_FLOAT rinv = static_cast<KK_FLOAT>(1.0)/r;
    const KK_FLOAT delta = radsum - r;
    const KK_FLOAT dR = delta*Reff;

    // effective mass, a frozen particle counts as infinitely heavy

    const KK_FLOAT jmass = rmass[j];
    KK_FLOAT meff = imass*jmass/(imass + jmass);
    if (mask_i & freeze_group_bit) meff = jmass;
    if (mask[j] & freeze_group_bit) meff = imass;

    // relative translational velocity and its normal and tangential parts

    const KK_FLOAT vr0 = vx_i - v(j,0);
    const KK_FLOAT vr1 = vy_i - v(j,1);
    const KK_FLOAT vr2 = vz_i - v(j,2);

    const KK_FLOAT nx0 = rinv*dx0;
    const KK_FLOAT nx1 = rinv*dx1;
    const KK_FLOAT nx2 = rinv*dx2;

    const KK_FLOAT vnnr = vr0*nx0 + vr1*nx1 + vr2*nx2;
    const KK_FLOAT vt0 = vr0 - vnnr*nx0;
    const KK_FLOAT vt1 = vr1 - vnnr*nx1;
    const KK_FLOAT vt2 = vr2 - vnnr*nx2;

    // relative rotational velocity and relative tangential velocity

    const KK_FLOAT wr0 = irad*omegax_i + jrad*omega(j,0);
    const KK_FLOAT wr1 = irad*omegay_i + jrad*omega(j,1);
    const KK_FLOAT wr2 = irad*omegaz_i + jrad*omega(j,2);

    const KK_FLOAT vtr0 = vt0 - (wr1*nx2 - wr2*nx1);
    const KK_FLOAT vtr1 = vt1 - (wr2*nx0 - wr0*nx2);
    const KK_FLOAT vtr2 = vt2 - (wr0*nx1 - wr1*nx0);

    // normal force: Hertz with material properties, Tsuji type damping

    const KK_FLOAT contact_radius = Kokkos::sqrt(dR);
    const KK_FLOAT Fnormal = p.kn*contact_radius*delta;

    KK_FLOAT sqrt1 = 0;
    if (delta > static_cast<KK_FLOAT>(0.0)) {
      sqrt1 = meff*Fnormal/delta;
      if (sqrt1 < static_cast<KK_FLOAT>(0.0)) sqrt1 = 0;
    }
    const KK_FLOAT damp_prefactor = p.damp*Kokkos::sqrt(sqrt1);
    const KK_FLOAT Fdamp = -damp_prefactor*vnnr;

    const KK_FLOAT Fntot = Fnormal + Fdamp;
    const KK_FLOAT Fncrit = Kokkos::fabs(Fntot);

    // tangential force: Mindlin model with the history stored as a force

    const KK_FLOAT damp_t = p.xt*damp_prefactor;
    const KK_FLOAT Fscrit = Fncrit*p.mu;
    const KK_FLOAT k_scaled = p.kt*contact_radius;

    const int hoff = size_history_kk*jj + p.history_index;
    KK_FLOAT h0 = d_firsthistory(i,hoff);
    KK_FLOAT h1 = d_firsthistory(i,hoff+1);
    KK_FLOAT h2 = d_firsthistory(i,hoff+2);

    // on unloading, rescale the shear force

    if (p.rescale_flag) {
      const KK_FLOAT aprev = d_firsthistory(i,hoff+3);
      if (contact_radius < aprev) {
        const KK_FLOAT scale = contact_radius/aprev;
        h0 = scale*h0;
        h1 = scale*h1;
        h2 = scale*h2;
      }
    }

    if (HISTORYUPDATE) {

      // rotate the stored force into the current tangential plane and
      // rescale it to its previous magnitude

      const KK_FLOAT rsht = h0*nx0 + h1*nx1 + h2*nx2;
      if (Kokkos::fabs(rsht) > (static_cast<KK_FLOAT>(EPSILON)*Fscrit)) {
        const KK_FLOAT shrmag = Kokkos::sqrt(h0*h0 + h1*h1 + h2*h2);
        h0 = h0 - rsht*nx0;
        h1 = h1 - rsht*nx1;
        h2 = h2 - rsht*nx2;
        const KK_FLOAT prjmag = Kokkos::sqrt(h0*h0 + h1*h1 + h2*h2);
        KK_FLOAT scale = 0;
        if (prjmag > static_cast<KK_FLOAT>(0.0)) scale = shrmag/prjmag;
        h0 = scale*h0;
        h1 = scale*h1;
        h2 = scale*h2;
      }

      // incremental tangential force

      const KK_FLOAT kdt = -k_scaled*dt_kk;
      h0 = h0 + kdt*vtr0;
      h1 = h1 + kdt*vtr1;
      h2 = h2 + kdt*vtr2;

      if (p.rescale_flag) d_firsthistory(i,hoff+3) = contact_radius;
    }

    // tangential force = stored force + tangential velocity damping

    const KK_FLOAT fdamp0 = -damp_t*vtr0;
    const KK_FLOAT fdamp1 = -damp_t*vtr1;
    const KK_FLOAT fdamp2 = -damp_t*vtr2;

    KK_FLOAT fs0 = h0 + fdamp0;
    KK_FLOAT fs1 = h1 + fdamp1;
    KK_FLOAT fs2 = h2 + fdamp2;

    // Coulomb limit: sliding contact

    const KK_FLOAT magfs = Kokkos::sqrt(fs0*fs0 + fs1*fs1 + fs2*fs2);
    if (magfs > Fscrit) {
      const KK_FLOAT shrmag = Kokkos::sqrt(h0*h0 + h1*h1 + h2*h2);
      if (shrmag != static_cast<KK_FLOAT>(0.0)) {
        const KK_FLOAT scale = Fscrit/magfs;
        fs0 = scale*fs0;
        fs1 = scale*fs1;
        fs2 = scale*fs2;
        h0 = fs0 - fdamp0;
        h1 = fs1 - fdamp1;
        h2 = fs2 - fdamp2;
      } else {
        fs0 = fs1 = fs2 = 0;
      }
    }

    d_firsthistory(i,hoff) = h0;
    d_firsthistory(i,hoff+1) = h1;
    d_firsthistory(i,hoff+2) = h2;

    // total force and torques with the contact point as lever arm

    KK_FLOAT fx = Fntot*nx0 + fs0;
    KK_FLOAT fy = Fntot*nx1 + fs1;
    KK_FLOAT fz = Fntot*nx2 + fs2;

    const KK_FLOAT tor0 = -(nx1*fs2 - nx2*fs1);
    const KK_FLOAT tor1 = -(nx2*fs0 - nx0*fs2);
    const KK_FLOAT tor2 = -(nx0*fs1 - nx1*fs0);

    const KK_FLOAT dist_i = irad - static_cast<KK_FLOAT>(0.5)*delta;
    const KK_FLOAT dist_j = jrad - static_cast<KK_FLOAT>(0.5)*delta;

    fx = factor_lj*fx;
    fy = factor_lj*fy;
    fz = factor_lj*fz;
    fx_i += static_cast<KK_ACC_FLOAT>(fx);
    fy_i += static_cast<KK_ACC_FLOAT>(fy);
    fz_i += static_cast<KK_ACC_FLOAT>(fz);

    torquex_i += static_cast<KK_ACC_FLOAT>(factor_lj*(dist_i*tor0));
    torquey_i += static_cast<KK_ACC_FLOAT>(factor_lj*(dist_i*tor1));
    torquez_i += static_cast<KK_ACC_FLOAT>(factor_lj*(dist_i*tor2));

    if (NEWTON_PAIR || j < nlocal) {
      a_f(j,0) -= static_cast<KK_ACC_FLOAT>(fx);
      a_f(j,1) -= static_cast<KK_ACC_FLOAT>(fy);
      a_f(j,2) -= static_cast<KK_ACC_FLOAT>(fz);
      a_torque(j,0) += static_cast<KK_ACC_FLOAT>(factor_lj*(dist_j*tor0));
      a_torque(j,1) += static_cast<KK_ACC_FLOAT>(factor_lj*(dist_j*tor1));
      a_torque(j,2) += static_cast<KK_ACC_FLOAT>(factor_lj*(dist_j*tor2));
    }

    if (VFLAG)
      ev_tally_xyz<NEIGHFLAG, NEWTON_PAIR>(ev, i, j, fx, fy, fz, dx0, dx1, dx2);
  }

  a_f(i,0) += fx_i;
  a_f(i,1) += fy_i;
  a_f(i,2) += fz_i;
  a_torque(i,0) += torquex_i;
  a_torque(i,1) += torquey_i;
  a_torque(i,2) += torquez_i;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int NEWTON_PAIR, int VFLAG, int HISTORYUPDATE>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void PairGranularKokkos<DeviceType>::operator()(TagPairGranularCompute<NEIGHFLAG,NEWTON_PAIR,VFLAG,HISTORYUPDATE>, const int ii) const {
  EV_FLOAT ev;
  this->template operator()<NEIGHFLAG,NEWTON_PAIR,VFLAG,HISTORYUPDATE>(TagPairGranularCompute<NEIGHFLAG,NEWTON_PAIR,VFLAG,HISTORYUPDATE>(), ii, ev);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int NEWTON_PAIR>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void PairGranularKokkos<DeviceType>::ev_tally_xyz(EV_FLOAT &ev, int i, int j,
                                                  KK_FLOAT fx, KK_FLOAT fy, KK_FLOAT fz,
                                                  KK_FLOAT delx, KK_FLOAT dely, KK_FLOAT delz) const
{
  Kokkos::View<KK_ACC_FLOAT*[6], typename DAT::t_kkacc_1d_6::array_layout,typename KKDevice<DeviceType>::value,Kokkos::MemoryTraits<AtomicF<NEIGHFLAG>::value> > v_vatom = d_vatom;

  if (vflag_global || vflag_atom) {
    const KK_ACC_FLOAT v_acc[6] =
      { static_cast<KK_ACC_FLOAT>(delx*fx),
        static_cast<KK_ACC_FLOAT>(dely*fy),
        static_cast<KK_ACC_FLOAT>(delz*fz),
        static_cast<KK_ACC_FLOAT>(delx*fy),
        static_cast<KK_ACC_FLOAT>(delx*fz),
        static_cast<KK_ACC_FLOAT>(dely*fz) };

    if (vflag_global) {
      if (NEWTON_PAIR) {
        for (int n = 0; n < 6; n++)
          ev.v[n] += v_acc[n];
      } else {
        if (i < nlocal) {
          for (int n = 0; n < 6; n++)
            ev.v[n] += static_cast<KK_ACC_FLOAT>(0.5) * v_acc[n];
        }
        if (j < nlocal) {
          for (int n = 0; n < 6; n++)
            ev.v[n] += static_cast<KK_ACC_FLOAT>(0.5) * v_acc[n];
        }
      }
    }

    if (vflag_atom) {
      if (NEWTON_PAIR || i < nlocal) {
        for (int n = 0; n < 6; n++)
          v_vatom(i,n) += static_cast<KK_ACC_FLOAT>(0.5) * v_acc[n];
      }
      if (NEWTON_PAIR || j < nlocal) {
        for (int n = 0; n < 6; n++)
          v_vatom(j,n) += static_cast<KK_ACC_FLOAT>(0.5) * v_acc[n];
      }
    }
  }
}

namespace LAMMPS_NS {
template class PairGranularKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class PairGranularKokkos<LMPHostType>;
#endif
}
