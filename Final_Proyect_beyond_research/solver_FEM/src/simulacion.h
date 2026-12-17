// ---------------------------------------------------------------------
//  Simulacion: el "director de orquesta".
//
//  Posee la malla y las piezas intercambiables (problema, discretización,
//  integrador) que se eligen por nombre desde el .prm, y ofrece los
//  servicios que el integrador necesita.
// ---------------------------------------------------------------------
#pragma once

#include "discretizacion.h"
#include "integrador.h"
#include "parametros.h"
#include "problema.h"
#include "refinamiento.h"
#include "salida.h"
#include "solver_lineal.h"

#include <deal.II/grid/tria.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <memory>

using namespace dealii;

template <int dim>
class Simulacion
{
public:
  explicit Simulacion(const Parametros &p);

  void run();

  // ----- Acceso ------------------------------------------------------------
  const Parametros     &parametros() const { return prm; }
  const Problema<dim>  &problema() const { return *problema_; }
  Discretizacion<dim>  &discretizacion() { return *discretizacion_; }
  Triangulation<dim>   &malla() { return triangulation; }
  Vector<double>       &solucion() { return solucion_; }

  // ----- Servicios para el integrador --------------------------------------

  // Reparte DoFs, reinicia M, A, b y ajusta el tamaño del vector solución
  void preparar_sistema();

  // Arma el precondicionador / factorización para la matriz S
  // (S = A en estacionario, S = M + theta dt A en theta)
  void inicializar_solver(const SparseMatrix<double> &S);
  // Resuelve S x = r -> solucion() (con la solución actual como valor
  // inicial) y aplica el postproceso del método. Devuelve iteraciones.
  unsigned int resolver(const Vector<double> &r);
  std::string  descripcion_solver() const { return solver_.descripcion(); }

  // Estacionario: adapta la malla (no hay solución que conservar)
  void refinar_malla();
  // Transitorio: adapta la malla y TRANSFIERE la solución a la malla nueva.
  // Deja el sistema preparado (DoFs repartidos) pero sin ensamblar.
  void refinar_y_transferir();

  // solucion() = condición inicial del problema (interpolada)
  void interpolar_condicion_inicial();

  // Datos para el paso de tiempo por CFL
  double h_minimo() const;
  double velocidad_maxima() const;

  void escribir_salida(unsigned int indice, double tiempo);

private:
  // El orden de declaración importa: la discretización (que tiene un
  // DoFHandler) debe destruirse ANTES que la malla.
  Parametros                            prm;
  Triangulation<dim>                    triangulation;
  std::unique_ptr<Problema<dim>>        problema_;
  std::unique_ptr<Discretizacion<dim>>  discretizacion_;
  std::unique_ptr<Integrador<dim>>      integrador_;
  std::unique_ptr<Refinamiento<dim>>    refinamiento_;
  SolverLineal                          solver_;
  Salida<dim>                           salida_;
  Vector<double>                        solucion_;
};
