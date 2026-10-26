// main.cpp -- SAD estimator kernel on STM32H755 (Cortex-M7).
//
// Mailbox HIL protocol:
//   The host (Renode script or real debugger) writes one frame into the
//   mailbox at 0x24001000, sets cmd=1, and waits for status=1.  The MCU
//   runs one step of AttUkf + QRAUKF (imu variant) and writes q_hat back.
//
// Mailbox layout (all little-endian, 4-byte aligned):
//   0x24001000  q_true[4]      (float)
//   0x24001010  w_true[3]      (float)
//   0x2400101C  tau[3]         (float)
//   0x24001028  q_meas[4]      (float)
//   0x24001038  meas_valid     (uint32, 0/1)
//   0x2400103C  dt             (float)
//   0x24001040  cmd            (uint32: 0 idle, 1 step, 2 reset)
//   0x24001044  status         (uint32: 0 busy, 1 done)
//   0x24001048  att_q_hat[4]   (float, MCU -> host)
//   0x24001058  qra_q_hat[4]   (float, MCU -> host)

#include "sad_types.h"
#include "sad_att_ukf.h"
#include "sad_qraukf.h"

#include <cstdint>
#include <cstring>

extern "C" { void SystemInit(void); }

volatile std::uint32_t g_done = 0;
volatile std::uint32_t g_iters = 0;

static void fpu_enable(void) {
    *reinterpret_cast<volatile std::uint32_t*>(0xE000ED88u) |= (0xFu << 20);
    __asm__ volatile ("dsb");
    __asm__ volatile ("isb");
}

static void gpio_init(void) {
    *reinterpret_cast<volatile std::uint32_t*>(0x580244E0u) |= (1u << 1);
    volatile std::uint32_t* moder = reinterpret_cast<volatile std::uint32_t*>(0x58020400u);
    *moder = (*moder & ~(3u << 0)) | (1u << 0);
}
static void led_on(void) {
    *reinterpret_cast<volatile std::uint32_t*>(0x58020414u) |= (1u << 0);
}

int main(void) {
    SystemInit();
    fpu_enable();
    gpio_init();

    // Mailbox pointers
    volatile float*    IN       = reinterpret_cast<volatile float*>   (0x24001000u);
    volatile std::uint32_t* CMD = reinterpret_cast<volatile std::uint32_t*>(0x24001040u);
    volatile std::uint32_t* ST  = reinterpret_cast<volatile std::uint32_t*>(0x24001044u);
    volatile float* ATT_RES     = reinterpret_cast<volatile float*>   (0x24001048u);
    volatile float* QRA_RES    = reinterpret_cast<volatile float*>   (0x24001058u);

    // Filters (imu variant)
    sad::AttUkfParams up;
    up.enabled = true;
    up.alpha = 0.041754865296506245; up.beta = 2.0; up.kappa = 0.0;
    up.gamma = 7.890065287076296; up.q_obs = 9.999999936387264e-07;
    up.q_gyro = 1.3484409821475885e-09; up.q_bias = 1.9369063625900956e-09;
    up.p0_att = 1e-8; up.p0_bias = 1e-8; up.gate_sigma = 5.0;
    up.rate_source = sad::AttUkfParams::RateSource::Imu;
    up.inertia = sad::Vec3(1.0, 1.0, 1.0);
    sad::AttUkfState us; sad::att_ukf_init(us, up);

    sad::QraUkfParams qp;
    qp.enabled = true;
    qp.alpha = 0.005654771079971104; qp.beta = 2.0; qp.kappa = 0.0;
    qp.gamma = 37.28870631160345; qp.q_obs = 1.1586328595315525e-08;
    qp.q_gyro = 5.4719761451792385e-09; qp.q_bias = 2.620209300415231e-10;
    qp.p0_att = 1e-8; qp.p0_bias = 1e-8; qp.gate_sigma = 5.0;
    qp.huber_delta = 1.0006600069038458; qp.rho = 0.1684777281285375;
    qp.adapt = true; qp.rate_source = sad::QraUkfParams::RateSource::Imu;
    qp.inertia = sad::Vec3(1.0, 1.0, 1.0);
    sad::QraUkfState qs; sad::qraukf_init(qs, qp);

    *CMD = 0; *ST = 1;   // ready

    for (;;) {
        while (*CMD == 0) { }  // busy-wait (Renode writes do not wake WFI)
        if (*CMD == 2) {
            sad::att_ukf_reset(us);
            sad::qraukf_reset(qs);
            *CMD = 0; *ST = 1;
            continue;
        }
        // read inputs
        sad::Vec4 qtrue(IN[0], IN[1], IN[2], IN[3]);
        sad::Vec3 wtrue(IN[4], IN[5], IN[6]);
        sad::Vec3 tau(IN[7], IN[8], IN[9]);
        sad::Vec4 qmeas(IN[10], IN[11], IN[12], IN[13]);
        bool valid = (IN[14] != 0.0f);
        float dt = IN[15];

        sad::AttUkfInput ui;
        ui.omega_meas = wtrue; ui.q_meas = qmeas; ui.q_valid = valid;
        ui.torque_cmd = tau; ui.dt = dt;
        sad::AttUkfOutput uo;
        sad::att_ukf_step(ui, us, uo, dt);

        sad::QraUkfInput qi;
        qi.omega_meas = wtrue; qi.q_meas = qmeas; qi.q_valid = valid;
        qi.torque_cmd = tau; qi.dt = dt;
        sad::QraUkfOutput qo;
        sad::qraukf_step(qi, qs, qo, dt);

        for (int i = 0; i < 4; i++) { ATT_RES[i] = (float)uo.q_hat[i]; QRA_RES[i] = (float)qo.q_hat[i]; }
        g_iters++;
        *CMD = 0;
        *ST = 1;
    }
}
