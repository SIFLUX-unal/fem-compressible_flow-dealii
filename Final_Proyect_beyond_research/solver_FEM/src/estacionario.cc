// ---------------------------------------------------------------------
//  Integrador "estacionario":  A phi = b  sobre una secuencia de mallas
//  adaptadas.
//
//  Cada ciclo:  (refinar) -> preparar sistema -> ensamblar -> resolver -> salida
//  Es el mismo bucle de run() de tu Step 9 / Ejercicio 3.
//  (M también se ensambla, pero aquí no se usa)
// ---------------------------------------------------------------------
#include "integrador.h"
#include "simulacion.h"

#include <deal.II/base/timer.h>

#include <algorithm>
#include <iomanip>
#include <iostream>

template <int dim>
class Estacionario : public Integrador<dim>
{
public:
  explicit Estacionario(const Parametros &p)
    : ciclos(p.ciclos)
  {}

  void ejecutar(Simulacion<dim> &sim) override
  {
    for (unsigned int ciclo = 0; ciclo < ciclos; ++ciclo)
      {
        std::cout << "Ciclo " << ciclo << ':' << std::endl;

        if (ciclo > 0)
          sim.refinar_malla();

        std::cout << "   Celdas activas: " << sim.malla().n_active_cells()
                  << std::endl;

        sim.preparar_sistema();
        std::cout << "   DoFs:           " << sim.discretizacion().n_dofs()
                  << std::endl;

        Timer t_ensamble;
        sim.discretizacion().ensamblar();
        t_ensamble.stop();

        Timer t_solver;
        sim.inicializar_solver(sim.discretizacion().matriz_A());
        const unsigned int it = sim.resolver(sim.discretizacion().rhs_b());
        t_solver.stop();

        const auto &sol = sim.solucion();
        const auto  mm  = std::minmax_element(sol.begin(), sol.end());
        std::cout << "   " << sim.descripcion_solver() << ": " << it
                  << " iteraciones\n"
                  << "   Tiempo ensamble: " << t_ensamble.wall_time()
                  << " s,  solver: " << t_solver.wall_time() << " s\n"
                  << "   phi en [" << *mm.first << ", " << *mm.second << "]"
                  << ",  ||phi||_2 = " << std::setprecision(10) << sol.l2_norm()
                  << std::setprecision(6) << std::endl;

        // En el .pvd el "tiempo" de cada archivo es el número de ciclo
        sim.escribir_salida(ciclo, ciclo);
      }
  }

private:
  const unsigned int ciclos;
};


namespace
{
  const Registrador<RegistroIntegrador<2>, Estacionario<2>> registro_2d("estacionario");
  const Registrador<RegistroIntegrador<3>, Estacionario<3>> registro_3d("estacionario");
} // namespace
