// ---------------------------------------------------------------------
//  Salida: escribe la solución en formato VTU (para ParaView), la malla real
//  en <prefijo>_malla-XXXX.vtu, y mantiene
//  un archivo  <prefijo>.pvd  que agrupa todos los .vtu con su tiempo.
//  Abriendo el .pvd en ParaView se recorre la serie con el botón de play
//  (en estacionario el "tiempo" es el número de ciclo de refinamiento).
// ---------------------------------------------------------------------
#pragma once

#include "discretizacion.h"
#include "parametros.h"

#include <deal.II/lac/vector.h>

#include <string>
#include <utility>
#include <vector>

using namespace dealii;

template <int dim>
class Salida
{
public:
  explicit Salida(const Parametros &p)
    : carpeta(p.carpeta_salida)
    , prefijo(p.prefijo_salida)
  {}

  void escribir(const Discretizacion<dim> &disc,
                const Vector<double>      &solucion,
                unsigned int               indice,
                double                     tiempo);

private:
  const std::string carpeta;
  const std::string prefijo;

  // (tiempo, nombre del .vtu) de todo lo escrito hasta ahora
  std::vector<std::pair<double, std::string>> registros;
};
