// ---------------------------------------------------------------------
//  Integrador "theta":
//
//    (M + theta dt A) phi^{n+1} = (M - (1-theta) dt A) phi^n + dt b
//
//    theta = 0.5 : Crank-Nicolson (2o orden)
//    theta = 1.0 : Euler implícito (1er orden, muy disipativo pero robusto)
//    theta = 0.0 : Euler explícito (pero resolviendo con M: no lo uses así)
//
//  Funciona con cualquier método (galerkin, supg, dg). La matriz del
//  sistema S = M + theta dt A no cambia entre pasos mientras no cambien la
//  malla ni dt, así que S y su precondicionador se arman en
//  preparar_esquema() y en cada paso solo se arma el lado derecho.
//
//  Condiciones de Dirichlet (FE_Q): como sus valores no cambian en el tiempo,
//  entran por b (ensamblado con las restricciones) y el postproceso
//  (distribute) los reimpone tras cada solución. Es equivalente a tu
//  apply_boundary_values de L_plate.
// ---------------------------------------------------------------------
#include "integrador_temporal.h"

#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <sstream>

template <int dim>
class Theta : public IntegradorTemporal<dim>
{
public:
  explicit Theta(const Parametros &p)
    : IntegradorTemporal<dim>(p)
    , theta(p.theta)
  {}

protected:
  std::string nombre_esquema() const override
  {
    std::ostringstream s;
    s << "theta = " << theta
      << (theta == 0.5 ? " (Crank-Nicolson)" :
          theta == 1.0 ? " (Euler implicito)" : "");
    return s.str();
  }

  void preparar_esquema(Simulacion<dim> &sim, const double dt) override
  {
    auto &d = sim.discretizacion();
    d.ensamblar();

    // S = M + theta dt A   (mismo patrón de dispersión que M y A)
    S.reinit(d.patron());
    S.copy_from(d.matriz_M());
    S.add(theta * dt, d.matriz_A());

    sim.inicializar_solver(S);

    r.reinit(d.n_dofs());
    tmp.reinit(d.n_dofs());
  }

  unsigned int paso(Simulacion<dim> &sim, const double dt) override
  {
    const auto &d   = sim.discretizacion();
    const auto &phi = sim.solucion();

    // r = M phi^n - (1-theta) dt A phi^n + dt b
    d.matriz_M().vmult(r, phi);
    d.matriz_A().vmult(tmp, phi);
    r.add(-(1.0 - theta) * dt, tmp);
    r.add(dt, d.rhs_b());

    // phi^n entra como valor inicial de GMRES (ya está cerca de phi^{n+1})
    return sim.resolver(r);
  }

private:
  const double         theta;
  SparseMatrix<double> S;
  Vector<double>       r, tmp;
};


namespace
{
  const Registrador<RegistroIntegrador<2>, Theta<2>> registro_2d("theta");
  const Registrador<RegistroIntegrador<3>, Theta<3>> registro_3d("theta");
} // namespace
