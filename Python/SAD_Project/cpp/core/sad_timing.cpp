#include "sad_timing.h"

namespace sad {

thread_local TimingAccum g_timing;

const char* timing_slot_name(int slot) {
    switch (slot) {
        case TSun:            return "sun_step";
        case TSunPointQuat:   return "  sun_point_quat";
        case TStarTracker:    return "startracker_step";
        case TAttUkf:         return "att_ukf_step";
        case TQraUkf:         return "qraukf_step";
        case TMission:        return "mission_step";
        case TQuatPD:         return "quatpd_step";
        case TAlloc:          return "thruster_allocate";
        case TAllocBuildA:    return "  alloc_build_A";
        case TAllocSVD:       return "  alloc_jacobiSVD";
        case TAllocClamp:     return "  alloc_clamp_scale";
        case TAllocSolve:     return "  alloc_solve";
        case TAllocInit:      return "allocator_init";
        case TAllocBlocks:    return "  alloc_blocks";
        case TAllocL1:        return "  alloc_l1_blocks";
        case TThrusterStep:   return "thruster_step";
        case TThrNorm:        return "  thr_dir_normalize";
        case TDynamics:       return "dynamics_step";
        case TDynamicsAlloc:  return "  dyn_vector_allocs";
        case TRhsTotal:       return "  rhs_total(4 stages)";
        case TRhsDcm:         return "    rhs_quat_to_dcm";
        case TRhsGravityGrad: return "    rhs_gravity_grad";
        case TRhsQuatDeriv:   return "    rhs_quat_deriv";
        case TKpi:            return "kpi_bookkeeping";
        case TDispersion:     return "dispersion";
        case TPerRunSetup:    return "per_run_setup";
        case TLoopOverhead:   return "loop_iteration_total";
        // QRAUKF internals: two leading spaces keep the existing table's
        // child indentation.
        case TQraSigmaMeas:   return "  qraukf_sigma_meas";
        case TQraMeasModel:   return "  qraukf_meas_model";
        case TQraMeasCov:     return "  qraukf_meas_cov";
        case TQraMeasSolve:   return "  qraukf_meas_solve";
        case TQraAdapt:       return "  qraukf_adapt";
        case TQraGauge:       return "  qraukf_gauge";
        case TQraSigmaPred:   return "  qraukf_sigma_pred";
        case TQraPredict:     return "  qraukf_predict";
        case TQraNoise:       return "  qraukf_noise";
        case TQraCoast:       return "  qraukf_coast";
        case TQraRateModel:   return "  qraukf_rate_model";
        case TQraRateMeas:    return "  qraukf_rate_meas";
        case TQraBuildLLT:    return "    qraukf_build_llt";
        case TQraBuildPoints: return "    qraukf_build_points";
        case TQraSolveGate:   return "    qraukf_solve_gate";
        case TQraSolveFactor: return "    qraukf_solve_factor";
        case TQraSolveGain:   return "    qraukf_solve_gain";
        case TQraSolveCov:    return "    qraukf_solve_cov";
        case TQraZeroPredict: return "  qraukf_zero_predict";
        case TEnvironment:    return "environment";
        case TGuidance:       return "guidance_target";
        case TTelemetry:      return "fill_telemetry";
        case TSummary:        return "finish_summary";
        default:              return "?";
    }
}

} // namespace sad
