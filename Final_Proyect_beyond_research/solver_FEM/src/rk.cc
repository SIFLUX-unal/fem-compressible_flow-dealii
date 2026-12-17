// ---------------------------------------------------------------------
//  Integrador "rk": Runge-Kutta explícito sobre
//
//        dphi/dt = G(phi) = M^{-1} ( b - A phi )
//
//    Orden RK = 1 : Euler explícito
//    Orden RK = 2 : Heun
//    Orden RK = 3 : SSP-RK3 (Shu-Osher; no crea oscilaciones nuevas)
//    Orden RK = 4 : RK4 clásico
//
//  Necesita aplicar M^{-1} en cada etapa, así que solo sirve con métodos
//  donde eso es barato y exacto: DG (M diagonal por bloques). Con FE_Q
//  habría que resolver un sistema con M en cada etapa -> usa "theta".
//
//  Es explícito: dt está limitado por estabilidad. Usa CFL > 0 en el .prm
//  (dt = CFL h_min / ((2p+1)|u|max), como en tu adveccion_dg_transitorio).
// ---------------------------------------------------------------------
#include "integrador_temporal.h"

#include <deal.II/lac/vector.h>

template <int dim>
class RungeKutta : public IntegradorTemporal<dim>
{
public:
  explicit RungeKutta(const Parametros &p)
    : IntegradorTemporal<dim>(p)
    , orden(p.orden_rk)
  {}

protected:
  std::string nombre_esquema() const override
  {
    const char *nombres[] = {"", "Euler explicito", "Heun", "SSP-RK3", "RK4"};
    return "Runge-Kutta orden " + std::to_string(orden) + " (" +
           nombres[orden] + ")";
  }

  void preparar_esquema(Simulacion<dim> &sim, double /*dt*/) override
  {
    auto &d = sim.discretizacion();
    AssertThrow(d.admite_explicito(),
                ExcMessage("El integrador 'rk' necesita un metodo con M^{-1} "
                           "explicita (hoy: dg). Con galerkin o supg usa "
                           "'theta'."));
    d.ensamblar();

    const auto n = d.n_dofs();
    for (auto *v : {&k1, &k2, &k3, &k4, &aux, &tmp})
      v->reinit(n);
  }

  unsigned int paso(Simulacion<dim> &sim, const double dt) override
  {
    const auto &d   = sim.discretizacion();
    auto       &phi = sim.solucion();

    // k = G(a) = M^{-1} (b - A a)
    const auto G = [&](const Vector<double> &a, Vector<double> &k) {
      d.matriz_A().vmult(tmp, a);
      tmp *= -1.0;
      tmp += d.rhs_b();
      d.aplicar_masa_inversa(tmp, k);
    };

    switch (orden)
      {
        case 1: // Euler:  phi += dt G(phi)
          G(phi, k1);
          phi.add(dt, k1);
          break;

        case 2: // Heun:  phi += dt/2 (k1 + k2)
          G(phi, k1);
          aux = phi;
          aux.add(dt, k1);
          G(aux, k2);
          phi.add(0.5 * dt, k1, 0.5 * dt, k2);
          break;

        case 3: // SSP-RK3 (Shu-Osher)
          // u1 = phi + dt G(phi)
          G(phi, k1);
          aux = phi;
          aux.add(dt, k1);
          // u2 = 3/4 phi + 1/4 (u1 + dt G(u1))
          G(aux, k2);
          aux.add(dt, k2);
          aux.sadd(0.25, 0.75, phi);
          // phi = 1/3 phi + 2/3 (u2 + dt G(u2))
          G(aux, k3);
          aux.add(dt, k3);
          phi.sadd(1.0 / 3.0, 2.0 / 3.0, aux);
          break;

        default: // RK4 clásico
          G(phi, k1);
          aux = phi;
          aux.add(0.5 * dt, k1);
          G(aux, k2);
          aux = phi;
          aux.add(0.5 * dt, k2);
          G(aux, k3);
          aux = phi;
          aux.add(dt, k3);
          G(aux, k4);
          phi.add(dt / 6.0, k1, dt / 3.0, k2);
          phi.add(dt / 3.0, k3, dt / 6.0, k4);
          break;
      }

    return 0; // explícito: no hay iteraciones de solver
  }

private:
  const unsigned int orden;
  Vector<double>     k1, k2, k3, k4, aux, tmp;
};


namespace
{
  const Registrador<RegistroIntegrador<2>, RungeKutta<2>> registro_2d("rk");
  const Registrador<RegistroIntegrador<3>, RungeKutta<3>> registro_3d("rk");
} // namespace
