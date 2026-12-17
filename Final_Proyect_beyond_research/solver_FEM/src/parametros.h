// ---------------------------------------------------------------------
//  Parametros: todo lo que se elige desde el archivo .prm
// ---------------------------------------------------------------------
#pragma once

#include <deal.II/base/parameter_handler.h>

#include <string>

struct Parametros
{
  // --- Problema ---
  std::string  problema                 = "placa_L";
  unsigned int dimension                = 2;
  double       difusion                 = 0.005;
  unsigned int refinamientos_iniciales  = 2;

  // --- Método espacial ---
  std::string  metodo = "galerkin";
  unsigned int grado  = 3;
  std::string  tau_supg    = "optimo"; // optimo | raiz   (solo SUPG)
  double       factor_tau  = 1.0;      // multiplica a tau  (solo SUPG)

  // --- Integrador (estacionario, theta, rk...) ---
  std::string integrador = "estacionario";

  // --- Tiempo (solo integradores transitorios) ---
  double       tiempo_final       = 4.0;
  double       paso_tiempo        = 0.002;
  double       cfl                = 0.0;  // > 0: dt por CFL en vez de fijo
  double       theta              = 0.5;  // 0.5 Crank-Nicolson, 1 Euler implícito
  unsigned int orden_rk           = 4;    // 1, 2, 3 (SSP) o 4
  unsigned int pasos_refinamiento = 25;   // 0 = sin refinar
  unsigned int pasos_salida       = 10;

  // --- Solver lineal ---
  std::string  solver         = "gmres";
  std::string  precondicionador = "auto";
  double       tolerancia     = 1e-10;
  unsigned int max_iteraciones = 5000;
  unsigned int gmres_vectores = 50;

  // --- Refinamiento adaptativo ---
  unsigned int ciclos            = 6;
  double       fraccion_refinar  = 0.2;
  double       fraccion_coarsen  = 0.1;
  unsigned int niveles_extra_max = 5;

  // --- Salida y ejecución ---
  std::string  carpeta_salida = "resultados";
  std::string  prefijo_salida = "solucion";
  unsigned int hilos          = 0; // 0 = todos los disponibles

  // Declara las entradas del .prm (con sus valores por defecto).
  static void declarar(dealii::ParameterHandler &prm);
  // Copia lo leído del .prm a esta estructura.
  void leer(dealii::ParameterHandler &prm);
};
