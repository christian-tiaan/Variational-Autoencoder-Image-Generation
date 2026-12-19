"""Convenience entry point for the free local poster generator."""

from local_poster_generator.app import demo


if __name__ == "__main__":
    demo.queue(max_size=4).launch()
