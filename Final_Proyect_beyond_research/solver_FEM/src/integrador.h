// ---------------------------------------------------------------------
//  Integrador: CÓMO se recorre el problema en el tiempo (o la ausencia
//  de tiempo).
//
//    estacionario : ciclos de refinamiento adaptativo,  A phi = b
//    theta        : (M + theta dt A) phi^{n+1} = ...        (próximo paso)
//    rk           : Runge-Kutta explícito                   (próximo paso)
//
//  El integrador dirige el bucle principal y le pide servicios a la
//  Simulacion (preparar el sistema, resolver, refinar, escribir salida).
// ---------------------------------------------------------------------
#pragma once

#include "parametros.h"
#include "registro.h"

template <int dim>
class Simulacion;

template <int dim>
class Integrador
{
public:
  virtual ~Integrador() = default;

  virtual void ejecutar(Simulacion<dim> &sim) = 0;
};

template <int dim>
using RegistroIntegrador = Registro<Integrador<dim>, const Parametros &>;
