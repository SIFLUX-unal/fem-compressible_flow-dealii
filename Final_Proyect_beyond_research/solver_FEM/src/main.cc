// ---------------------------------------------------------------------
//  solver_fem: un "ANSYS chiquito" sobre deal.II
//
//  Uso:   ./solver_fem [archivo.prm]        (por defecto: parametros.prm)
//
//  Lee el .prm, elige problema / método / integrador por nombre
//  (ver registro.h) y ejecuta la simulación.
// ---------------------------------------------------------------------
#include "parametros.h"
#include "simulacion.h"

#include <deal.II/base/multithread_info.h>
#include <deal.II/base/parameter_handler.h>

#include <filesystem>
#include <fstream>
#include <iostream>

int main(int argc, char **argv)
{
  using namespace dealii;

  try
    {
      const std::string archivo_prm = (argc > 1) ? argv[1] : "parametros.prm";

      ParameterHandler ph;
      Parametros::declarar(ph);
      ph.parse_input(archivo_prm);

      Parametros p;
      p.leer(ph);

      // Hilos: 0 = todos los disponibles
      MultithreadInfo::set_thread_limit(
        p.hilos == 0 ? numbers::invalid_unsigned_int : p.hilos);

      // Copia de los parametros realmente usados, para reproducir la corrida
      std::filesystem::create_directories(p.carpeta_salida);
      std::ofstream usados(p.carpeta_salida + "/parametros_usados.prm");
      ph.print_parameters(usados, ParameterHandler::PRM);

      if (p.dimension == 2)
        Simulacion<2>(p).run();
      else
        Simulacion<3>(p).run();
    }
  catch (std::exception &exc)
    {
      std::cerr << "\n----------------------------------------------------\n"
                << "Excepcion:\n"
                << exc.what() << "\nAbortando.\n"
                << "----------------------------------------------------\n";
      return 1;
    }
  catch (...)
    {
      std::cerr << "Excepcion desconocida. Abortando." << std::endl;
      return 1;
    }

  return 0;
}
