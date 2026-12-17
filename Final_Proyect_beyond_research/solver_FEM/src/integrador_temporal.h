// ---------------------------------------------------------------------
//  IntegradorTemporal: base común de los integradores transitorios.
//
//  Resuelve el sistema semidiscreto       M dphi/dt + A phi = b
//
//  Aquí vive el BUCLE en el tiempo, que es igual para todos los esquemas:
//
//    condición inicial -> dt -> preparar esquema -> salida 0
//    repetir hasta T:
//       paso()                              (lo que cambia: theta, rk ...)
//       cada N pasos: refinar + transferir solución -> (dt) -> preparar esquema
//       cada K pasos: salida
//
//  Cada esquema concreto solo implementa dos funciones:
//    preparar_esquema(sim, dt) : se llama cada vez que cambia la malla o dt
//                                (ensamblar M, A, b y armar lo que necesite)
//    paso(sim, dt)             : avanza sim.solucion() de t a t + dt
//
//  Nota: por ahora u, g, f no dependen del tiempo, así que M, A y b solo se
//  reensamblan cuando cambia la malla (o dt, que entra en tau de SUPG).
//
//  Condición inicial: se interpola la del problema y LUEGO se imponen los
//  valores de Dirichlet (phi0 = g en el contorno), es decir, phi0 es
//  compatible con el contorno desde t = 0. Tu L_plate partía de phi0 = 0
//  también en la entrada y el contorno "se encendía" en el primer paso:
//  da otro transitorio inicial (con la misma solución a tiempos largos).
// ---------------------------------------------------------------------
#pragma once

#include "integrador.h"
#include "simulacion.h"

#include <deal.II/base/timer.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

template <int dim>
class IntegradorTemporal : public Integrador<dim>
{
public:
  explicit IntegradorTemporal(const Parametros &p)
    : T(p.tiempo_final)
    , dt_fijo(p.paso_tiempo)
    , cfl(p.cfl)
    , grado(p.grado)
    , cada_refinamiento(p.pasos_refinamiento)
    , cada_salida(p.pasos_salida)
  {}

  void ejecutar(Simulacion<dim> &sim) final
  {
    sim.preparar_sistema();
    sim.interpolar_condicion_inicial();

    double t  = 0.0;
    double dt = calcular_dt(sim, T);

    std::cout << "Esquema:     " << nombre_esquema() << '\n'
              << "dt inicial:  " << dt << "   (" << (cfl > 0 ? "CFL" : "fijo")
              << "),  pasos aprox: " << std::lround(T / dt) << '\n'
              << "Malla:       " << sim.malla().n_active_cells() << " celdas, "
              << sim.discretizacion().n_dofs() << " DoFs\n"
              << std::endl;

    sim.discretizacion().fijar_paso_tiempo(dt);
    preparar_esquema(sim, dt);

    unsigned int n_salida = 0;
    sim.escribir_salida(n_salida++, t);

    Timer reloj;
    for (unsigned int n = 1; t < T - 1e-12 * std::max(1.0, T); ++n)
      {
        const unsigned int it = paso(sim, dt);
        t += dt;

        const bool final = (t >= T - 1e-12 * std::max(1.0, T));

        // ---- Refinamiento adaptativo con transferencia de la solución
        if (cada_refinamiento > 0 && n % cada_refinamiento == 0 && !final)
          {
            sim.refinar_y_transferir();
            if (cfl > 0)
              dt = calcular_dt(sim, T - t); // h_min cambió
            sim.discretizacion().fijar_paso_tiempo(dt);
            preparar_esquema(sim, dt); // M y A dependen de la malla
            std::cout << "   AMR -> " << sim.malla().n_active_cells()
                      << " celdas, " << sim.discretizacion().n_dofs() << " DoFs";
            if (cfl > 0)
              std::cout << ",  dt = " << dt;
            std::cout << std::endl;
          }

        // ---- Salida
        if (n % cada_salida == 0 || final)
          {
            const auto &sol = sim.solucion();
            const auto  mm  = std::minmax_element(sol.begin(), sol.end());
            std::cout << "Paso " << n << ",  t = " << t << ",  ";
            if (it > 0)
              std::cout << it << " it,  ";
            std::cout << "phi en [" << *mm.first << ", " << *mm.second << "]"
                      << ",  ||phi||_2 = " << std::setprecision(10)
                      << sol.l2_norm() << std::setprecision(6) << std::endl;
            sim.escribir_salida(n_salida++, t);
          }
      }

    std::cout << "\nTiempo total del bucle: " << reloj.wall_time() << " s"
              << std::endl;
  }

protected:
  virtual void         preparar_esquema(Simulacion<dim> &sim, double dt) = 0;
  virtual unsigned int paso(Simulacion<dim> &sim, double dt)             = 0;
  virtual std::string  nombre_esquema() const                            = 0;

private:
  // dt base (fijo o por CFL), ajustado para que el tiempo restante se
  // recorra en un número ENTERO de pasos y se llegue exactamente a T
  double calcular_dt(Simulacion<dim> &sim, const double restante) const
  {
    double dt_base = dt_fijo;
    if (cfl > 0)
      {
        const double u_max = sim.velocidad_maxima();
        AssertThrow(u_max > 0,
                    ExcMessage("CFL > 0 pero la velocidad es nula en todo el dominio."));
        dt_base = cfl * sim.h_minimo() / ((2.0 * grado + 1.0) * u_max);
      }
    AssertThrow(dt_base > 0, ExcMessage("El paso de tiempo debe ser > 0."));

    const double n_pasos = std::max(1.0, std::ceil(restante / dt_base - 1e-9));
    return restante / n_pasos;
  }

  const double       T;
  const double       dt_fijo;
  const double       cfl;
  const unsigned int grado;
  const unsigned int cada_refinamiento;
  const unsigned int cada_salida;
};
