const BRAND_NAME = "Mandy";

const HandyTextLogo = ({
  width,
  height,
  className,
}: {
  width?: number;
  height?: number;
  className?: string;
}) => {
  return (
    <svg
      width={width}
      height={height}
      className={className}
      viewBox="0 0 212 52"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      role="img"
      aria-label="Mandy"
    >
      {/* Subtle 3-bar acoustic wave mark in muted deep teal */}
      <rect
        x="4"
        y="19"
        width="6"
        height="16"
        rx="3"
        fill="var(--color-logo-primary)"
        opacity="0.72"
      />
      <rect
        x="14"
        y="10"
        width="6"
        height="34"
        rx="3"
        fill="var(--color-logo-primary)"
      />
      <rect
        x="24"
        y="16"
        width="6"
        height="22"
        rx="3"
        fill="var(--color-logo-primary)"
        opacity="0.86"
      />
      <text
        x="42"
        y="37"
        fill="var(--color-text)"
        fontFamily="var(--font-display)"
        fontSize="33"
        fontWeight="700"
        letterSpacing="-0.03em"
      >
        {BRAND_NAME}
      </text>
    </svg>
  );
};

export default HandyTextLogo;
